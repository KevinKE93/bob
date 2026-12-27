"""Build local Win64 Bob with separate software and hardware HIP modules."""
from pathlib import Path
import argparse

HERE = Path(__file__).resolve().parent
import hip_build as base
from win64 import once
from optimize import optimize
from instrument import instrument


def patch(path, *edits, append=''):
    code = path.read_text('utf8')
    for target, value in edits:
        code = once(code, target, value)
    path.write_text(code + append, 'utf8', newline='\n')


def sampled(kernel, balanced):
    s = once(kernel.decode(),'u32 bounce = 0, queued = 0, splits = 0;',
             'u32 bounce = 0, queued = 0, splits = 0, vertex = 0;')
    if balanced:
        begin = s.index('BOB_DEV F3 direct_sample(')
        end = s.index('BOB_DEV F3 sample_diffuse(',begin)
        sample = s[s.index('    LightSample ls;',begin):s.index('    if (ls.dist <= 0.0f',begin)]
        sample = once(sample, 'if (pdf <= 0.0f) return F3(0.0f);',
                      'if (pdf <= 0.0f) { LightSample bad = {}; return bad; }')
        s = (s[:begin]+'BOB_DEV LightSample candidate(const Scene& sc, F3 p, Rng& rng, u32 index) {\n'
             +sample+'    return ls;\n}\n\n'+s[end:])
    start = s.index('            for (u32 j = 0; j < nSamples; ++j) {')
    end = s.index('            float r = rng.f();',start)
    return (s[:start]+(HERE/('reservoir.hip' if balanced else 'lighting.hip')).read_text('utf8')+'\n'+s[end:]).encode()


def quality(kernel):
    # A scalar lobe choice must not split a 2D sample across Sobol pairs.
    s=once(kernel.decode(),'if (dim < 24u)', 'if (dim < 64u)')
    s=once(s,'    BOB_DEV F2 pair() {','''    BOB_DEV void align_pair() { dim += dim & 1u; }
    BOB_DEV F2 pair() {
        align_pair();''')
    s=once(s,'            for (u32 j = 0; j < nSamples; ++j) {',
           '''            for (u32 j = 0; j < nSamples; ++j) {
                rng.align_pair();''')
    marker='extern "C" __global__ void trace_pixels('
    s=once(s,marker,(HERE/'film.hip').read_text('utf8')+'\n'+marker)
    s=once(s,'pcoord + rng.pair()', 'pcoord + film_sample(rng,cfg->frame.z)')
    # Count similar neighbours whose estimated error exceeds 15% of
    # luminance. Carry the resulting flag in the sign of the deviation.
    s=once(s,'float neighborMax = 0.0f, varianceSum = 0.0f;',
           'u32 uncertain = 0; float neighborMax = 0.0f, varianceSum = 0.0f;')
    s=once(s,'varianceSum += variance;','''varianceSum += variance;
            if (variance > 0.0225f*(l+0.005f)*(l+0.005f)) {
                const u32 j = u32(qy)*w+u32(qx);
                const F3 da = a-xyz(pixels[j].albedo)*inv;
                const F3 dn = (xyz(pixels[i].normal)-xyz(pixels[j].normal))*inv;
                uncertain += dot(dn,dn)+4.0f*dot(da,da) < 0.01f;
            }''')
    s=once(s,'dst[i] = f4(c / vmax(a, 0.01f), sd);',
           'dst[i] = f4(c / vmax(a, 0.01f), uncertain >= 4u ? -sd : sd);')
    start=s.index('extern "C" __global__ void denoise_atrous(')
    end=s.index('// Final image stages',start)
    return (s[:start]+(HERE/'detail.hip').read_text('utf8')+'\n'+s[end:]).encode()


def extend(wd, kernel, soft):
    patch(wd/'cli.rs',
        ('gpu: bool,','gpu: bool, rt: bool, light_mode: u32, quality: bool,'),
        ('Opts { gpu: false,','Opts { gpu: false, rt: false, light_mode: 0, quality: false,'),
        ('"--gpu" => o.gpu = true,','"--gpu" => { o.gpu = true; o.rt = false; },'),
        ('"--cpu" => o.gpu = false,','''"--cpu" => { o.gpu = false; o.rt = false; },
            "--rt" => { o.gpu = true; o.rt = true; },
            "--quality" => o.quality = true,
            "--light-mode" => {
                o.light_mode = match next(i)?.as_str() {
                    "full" => 0, "balanced" => 1, "preview" => 2,
                    _ => return Err(st("--light-mode expects full, balanced or preview")),
                };
                i += 1;
            },'''),
        ('o.gpu = match next(i)?.as_str() {','''let device = next(i)?;
                o.rt = matches!(device.as_str(), "hiprt" | "rt");
                o.gpu = match device.as_str() {
                    "hiprt" | "rt" => true,'''),
        ('    if o.gpu && o.renders.is_empty()', '''    if o.quality && (!o.gpu || o.light_mode>0) {
        return Err(st("--quality requires --gpu or --rt and full light sampling"));
    }
    if !o.gpu && o.light_mode>0 {
        return Err(st("--light-mode requires --gpu or --rt"));
    }
    if o.gpu && o.renders.is_empty()'''),
        ('--device expects hip or cpu','--device expects hip, hiprt or cpu'),
        ('--device hip|cpu','--rt (RDNA2 hardware intersections), --device hip|hiprt|cpu, --light-mode full|balanced|preview (GPU, full by default), --quality (GPU, full lighting)'),
        ('render::render(sc, &all, o.gpu,','render::render(sc, &all, o.gpu, o.rt, if o.quality {3} else {o.light_mode},'),
        ('--gpu accelerates rendering only.', '--gpu and --rt accelerate rendering only.'),
        ('CPU + HIP gfx1030','CPU + HIP + RDNA2 RT gfx1030 frame+quality-r2'),
        (r'say(&format!("hip    {}\n", render::device()?));',
         r'''say(&format!("hip    {}\n", render::device()?));
            say("hiprt  same gfx1030 GPU, RDNA2 hardware BVH4 + triangles (--rt)\n");'''))
    mod = wd/'render'
    patch(wd/'render.rs',
        ('gpu: bool, clock: C','gpu: bool, rt: bool, light_mode: u32, clock: C'),
        ('exp, bl, nlights);','exp, bl, nlights, rt, light_mode);'))
    packed=(mod/'gpu.rs').read_text('utf8')
    old=packed[packed.index('    let mut vertices = Vec::with_capacity(n * 3);'):packed.index('    let edges: Vec<_>')]
    patch(mod/'gpu.rs',
        (old,'''    let reused = session.device.is_some();
    let reuse_name = if reused {"hit"} else if session.sequence {"miss"} else {"off"};
    let (vertices,triangles,attrs) = if reused {
        (Vec::new(),Vec::new(),Vec::new())
    } else if rt {
        let (tri,at) = pack_ordered(bvh,rt_triangle)?;
        (Vec::new(),tri,at)
    } else {
        let (v,at) = pack_ordered(bvh,|p| p)?;
        (v,Vec::new(),at)
    };
'''),
        ('nlights: usize,\n)','nlights: usize,\n    rt: bool,\n    light_mode: u32,\n)'),
        ('    let cfg = Config {', '''    let light_mode=if lights.len()>=4 || light_mode==3 {light_mode} else {0};
    let mode_name=["full","balanced","preview","full quality=on"][light_mode as usize];
    let cfg = Config {'''),
        ('jobs={}', 'jobs={} light_mode={mode_name} geometry_cache={reuse_name}'),
        ('let edges: Vec<_> = ctx.edges.iter().map(|&v| xyz(v, 0.0)).collect();',
         'let edges: Vec<_> = if reused { Vec::new() } else { ctx.edges.iter().map(|&v| xyz(v, 0.0)).collect() };'),
        ('let (nodes, root) = pack_pairs(bvh)?;', '''let (nodes,hw,root) = if let Some(ref saved) = session.device {
        (Vec::new(), Vec::new(), saved.root)
    } else {
    let (nodes,root) = pack_pairs(bvh)?;
    let (hw,root) = if rt { pack_rt_nodes(&nodes,root,n)? } else { (Vec::new(),root) };
    let nodes = if rt { Vec::new() } else { nodes };
    (nodes,hw,root)
    };'''),
        ('blob(&vertices),','if rt { blob(&triangles) } else { blob(&vertices) },'),
        ('blob(&nodes),','if rt { blob(&hw) } else { blob(&nodes) },'),
        ('&mut rgba,cfg.frame)','&mut rgba,cfg.frame,rt,light_mode,root,session.sequence,&mut session.device)'),
        ('let stats = format!(','''let backend = if rt {"hiprt"} else {"hip"};
    let stats = format!('''),
        ('render backend=hip ','render backend={backend} '),
        append='\npub(super) use winhip::Resident;\n'+(HERE/'rt_nodes.rs').read_text('utf8')+'\n'+(HERE/'packing.rs').read_text('utf8'))
    gpu = mod/'gpu'
    (gpu/'layout.rs').write_bytes((HERE/'layout.rs').read_bytes())
    optimize(wd)
    instrument(wd)
    code = kernel.decode()
    # Remove the software intersection functions from the RT translation unit.
    code = code[:code.index('BOB_DEV bool hit_tri(')] + code[code.index('BOB_DEV float reciprocal('):]
    # Shading, bevels and emissive triangles use the same triangle storage as RT.
    code = once(code,'BOB_DEV F3 geometric_normal(','''BOB_DEV void unpack_rt(const Scene& sc, u32 tri, float4 (&v)[3]) {
    const float4* p = sc.vertices + 4u * tri;
    v[0] = {p[0].x, p[0].y, p[0].z, 0.f};
    v[1] = {p[0].w, p[1].x, p[1].y, 0.f};
    v[2] = {p[1].z, p[1].w, p[2].x, 0.f};
}
BOB_DEV F3 geometric_normal(''')
    code = code.replace('const float4* v = sc.vertices + 3u * tri;', 'float4 v[3]; unpack_rt(sc,tri,v);')
    code = once(code, 'const float4* v = sc.vertices + e.tri * 3u;', 'float4 v[3]; unpack_rt(sc,e.tri,v);')
    code = code[:code.index('BOB_DEV float box_t(')] + code[code.index('BOB_DEV bool visible_through('):]
    code = (code[:code.index('// Surface rays need the closest hit.')]
            + (HERE/'rt_walk.hip').read_text('utf8') + '\n'
            + code[code.index('BOB_DEV bool closest_hit('):])
    code += '\n'+(HERE/'upload.hip').read_text('utf8')
    obj = base.compile_device(code.encode())
    opcode = b'image_bvh64_intersect_ray'
    if (opcode in base.compile_device(soft,disassemble=True)
            or base.compile_device(obj,disassemble=True).count(opcode)<4):
        raise RuntimeError('Unexpected gfx1030 RT instruction count')
    (gpu/'gfx1030-rt.co').write_bytes(obj)
    # Keep full-sampling machine code unchanged when grouped sampling is off.
    for mode in ('balanced','preview','quality'):
        for backend,src in [('hip',kernel),('rt',code.encode())]:
            obj = base.compile_device(quality(src) if mode=='quality' else sampled(src,mode=='balanced'))
            (gpu/f'{mode}-{backend}.co').write_bytes(obj)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--rustc',default='rustc.exe')
    args = p.parse_args()
    base.build(args.cache.resolve(),args.rustc,args.out.resolve(),extend)
