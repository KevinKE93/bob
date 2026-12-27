"""Checked transformations for the Rust compatibility build. Keep Rattle sources usable."""
from pathlib import Path
import re
from win64 import once

HERE=Path(__file__).resolve().parent


def model(source):
    # v1.0.1's compatibility pass emits two attributes on placements.
    # Newer Rust compilers are phasing out duplicate function attributes.
    source=once(source,'#[inline(never)]\n#[inline(never)]\nfn placements(',
                '#[inline(never)]\nfn placements(')
    source=once(source,'                let ts = self.tools(&a)?;\n                for t in &ts {',
        '''                let ts = self.tools(&a)?;
                if let Some(result)=crate::csg::through_cuts(&base,&ts) {
                    return Ok(mesh_val(result));
                }
                for t in &ts {''')
    source=once(source,'m = union_all(parts);','m = crate::csg::placed_union(parts);')
    # Generate the matcher from upstream's table so aliases cannot drift.
    aliases=re.search(r'const ALIASES: &str = "([^"]+)";',source)
    table=aliases.group(1).split()
    choices=' | '.join('("'+k+'","'+v+'")' for k,v in (word.split(':') for word in table))
    source=once(source,aliases.group(0),f'fn alias(k:&str,n:&str)->bool {{ matches!((k,n),{choices}) }}')
    source=once(source,'has_pair(ALIASES, k, name)','alias(k,name)')
    source=once(source,'if !has_pair(&asked, name, "") {',
                'if !asked.split_ascii_whitespace().any(|word|word==name) {')
    source=once(source,'if let Value::Mesh(m) = &v {\n                        let mut mm = (**m).clone();',
                'if let Value::Mesh(m) = v {\n                        let mut mm = *m;')
    for op in ['translate(t)','scale(s)']:
        source=once(source,'                m.transformed(&Mat::'+op+')\n',
                    '                m.transform(&Mat::'+op+');\n                m\n')
    source=once(source,'pub enum Expr {','pub enum Expr {\n    Ready(usize),')
    source=once(source,'pub struct Interp {','pub struct Interp {\n    ready:Vec<Option<Box<Mesh>>>,')
    source=once(source,'Interp { scene: Scene::new()', 'Interp { ready:Vec::new(), scene: Scene::new()')
    source=once(source,'        prog.reverse();','        self.ready=plan_solids(&mut prog,self.strict);\n        prog.reverse();')
    source=once(source,'            Expr::Num(v) => Ok(Value::Num(*v)),',
                '''            Expr::Ready(i) => Ok(Value::Mesh(self.ready[*i].take().ok_or("Invalid precomputed solid")?)),
            Expr::Num(v) => Ok(Value::Num(*v)),''')
    source=once(source,'let mut m = make_cyl(r, h, segs);',
                'let mut m = make_cyl(r, h, arc_steps(a,r,segs,false)?);')
    source=once(source,'let mut m = make_pipe(ro, ri, h, segs);',
                'let mut m = make_pipe(ro, ri, h, arc_steps(a,ro,segs,false)?);')
    source=once(source,'let mut m = make_cone(r0, r1, h, segs);',
                'let mut m = make_cone(r0, r1, h, arc_steps(a,fmax(r0,r1),segs,false)?);')
    source=once(source,'            make_sphere(r, segs, rings)',
                '            make_sphere(r, arc_steps(a,r,segs,false)?, arc_steps(a,r,rings,true)?)')
    source=once(source,'let mut m = make_torus(big, r, segs, rings);',
                'let mut m = make_torus(big, r, arc_steps(a,big+r,segs,false)?, arc_steps(a,r,rings,false)?);')
    return source+'\n'+(HERE/'model.rs').read_text('utf8')


def render(source):
    source=once(source,'    for m in parts {\n        let sh = shade(m);',
                '    shade_parts(parts, est, gpu, |m,sh| {')
    source=once(source,'            k = k.plus(3);\n        }\n    }\n    if tris.is_empty() {',
                '            k = k.plus(3);\n        }\n        Ok(())\n    })?;\n    if tris.is_empty() {')
    source+='\n'+(HERE/'prepare.rs').read_text('utf8')
    # A subtree has its own node indices and a disjoint slice of the
    # permutation. Rebase interior indices and leaf offsets as it is linked.
    start=source.index('        let mut nodes: Vec<Node> = Vec::with_capacity(n);')
    end=source.index('        // Free the build temporaries',start)
    split=source[start:end].replace('(*idx.at(k))','idx[k]').replace('(*idx.at(a))','idx[a]')
    split=once(split,'            let mut best_cost = rl(1e300);',
               '''            let bins = sah_bins::<B>(boxes, &idx[s..e], clo, chi);
            let mut best_cost = rl(1e300);''')
    begin=split.index('                    let mut bc = [0usize; B];')
    finish=split.index('                    let mut slo = ',begin)
    split=split[:begin]+'                    let (bc,bl,bh) = &bins[axis];\n'+split[finish:]
    # Only fork at the root of each slice. Assign workers in proportion to
    # the child sizes; isolated geometry can make the first split very uneven.
    def fork_at_root(match):
        indent=match[1]
        return indent+'''if ni==0 && workers>1 && n>=24576 {
'''+indent+'''    let (left,right)=idx.split_at_mut(mid);
'''+indent+'''    let lw=((workers*mid+n/2)/n).clamp(1,workers-1);
'''+indent+'''    let (a,b)=std::thread::scope(|scope|{
'''+indent+'''        let other=scope.spawn(||build_nodes(boxes,right,workers-lw));
'''+indent+'''        let a=build_nodes(boxes,left,lw);
'''+indent+'''        (a,other.join().expect("BVH worker failed"))
'''+indent+'''    });
'''+indent+'''    return join_nodes(nodes,a,b,mid);
'''+indent+'''}
'''+match[0]
    split,n=re.subn(r'^( +)let l = nodes\.len\(\);',fork_at_root,split,flags=re.M)
    if n!=2: raise ValueError('Unexpected SAH splitter')
    source=source[:start]+'''        let workers=if gpu {std::thread::available_parallelism().map_or(1,usize::from).min(12)} else {1};
        let nodes=build_nodes(&boxes,&mut idx,workers);
'''+source[end:]
    source=once(source,'        stack = Vec::new();\n','')
    source=once(source,'mut attrs: Vec<TriAttr>) -> Bvh {','mut attrs: Vec<TriAttr>, gpu:bool) -> Bvh {')
    source=once(source,'struct Bvh {','struct Bvh {\n    order: Vec<usize>,')
    source=once(source,'        let mut q = vec![0usize; n];',
                '        if !gpu {\n        let mut q = vec![0usize; n];')
    source=once(source,'Bvh { pairs, quads, root: kid(0), tris, attrs }',
                'Bvh { pairs, quads, root: kid(0), tris, attrs, order: idx }')
    source=once(source,'let (quads, first) = quads(&nodes, &tris);',
                '''}
        let (quads,first) = if gpu {
            (Vec::new(),nodes.iter().map(|node|node.start).collect::<Vec<u32>>())
        } else {quads(&nodes,&tris)};''')
    # Keep the CDF in exactly the same order as the packed primitives.
    source=once(source,'    while k < bvh.tris.len() {',
                '''    while k < bvh.tris.len() {
        let original = if gpu { bvh.order[k] } else { k };''')
    source=once(source,'(*bvh.attrs.at(k)).mat','(*bvh.attrs.at(original)).mat')
    source=once(source,'bvh.tris[k].e1.cross(bvh.tris[k].e2)',
                'bvh.tris[original].e1.cross(bvh.tris[original].e2)')
    source=once(source,'    let mut mats: Vec<Material> = Vec::new();\n','')
    source=once(source,'''        let mut mt = (*m.mat).clone();
        if mt.fx.x <= rl(0.0) {
            mt.fx.x = rs.round;
        }''','        let mt = frame_material(m,rs.round);')
    source=once(source,'    // Build geometry.', '''    let mut mats = Vec::with_capacity(parts.len()+1);
    let key = if session.sequence { geometry_key(parts,rs.round) } else { None };
    session.sequence = key.is_some();
    let reuse = session.saved.take().filter(|prev| Some(&prev.key) == key.as_ref());
    let (bvh,edges,mut tex,lo,hi) = if let Some(prev) = reuse {
        mats.extend(parts.iter().map(|m| frame_material(m,rs.round)));
        (prev.bvh, prev.edges, prev.tex, prev.lo, prev.hi)
    } else {
    session.device = None;
    // Build geometry.''')
    source=once(source,'    let ntris = tris.len();\n    let bvh = Bvh::build(tris, attrs);',
                '''    let bvh = Bvh::build(tris, attrs, gpu);
    (bvh, edges, tex, lo, hi)
    };
    let ntris = bvh.tris.len();''')
    source=once(source,'    while k < bvh.tris.len() {',
                '''    if mats.iter().any(|m|m.emissive.mul(m.emission_strength).max_comp()>rl(0.)) {
    while k < bvh.tris.len() {''')
    source=once(source,'    let spp = if rs.spp < 1','    }\n    let spp = if rs.spp < 1')
    source=once(source,'light_mode: u32, clock: C','light_mode: u32, session: &mut Session, clock: C')
    source=once(source,'        return gpu::render(&ctx,','        let result = gpu::render(&ctx,')
    source=once(source,'nlights, rt, light_mode);','''nlights, rt, light_mode, session)?;
        if let Some(key) = key {
            tex.truncate(parts.len()); // The optional ground is per-frame.
            session.saved = Some(Prepared { key, bvh, edges, tex, lo, hi });
        }
        return Ok(result);''')
    return source+'\n'+(HERE/'tree.rs').read_text('utf8')+'''
fn build_nodes(boxes:&[(V3,V3)],idx:&mut [usize],workers:usize)->Vec<Node> {
        let n=idx.len();
'''+split+'        nodes\n}\n'


def cli(s):
    s=once(s,'    let mut render_stats = String::new();',
           '''    session.sequence = o.gpu && n>1 && std::env::var_os("BOB_NO_REUSE").is_none();
    let mut render_stats = String::new();''')
    s=once(s,'    let mut it = Interp::new();',
           '    let mut session = render::Session::new(o.gpu && !o.renders.is_empty());\n    let mut it = Interp::new();')
    s=once(s,'fn render_frame(it:','fn render_frame(session: &mut render::Session, it:')
    s=once(s,'render_frame(&mut it,','render_frame(&mut session, &mut it,')
    s=once(s,'else {o.light_mode}, ||','else {o.light_mode}, session, ||')
    s=once(s,'    let mut chosen: Vec<(String, Mesh)> = Vec::new();',
           '    let mut chosen: Vec<(&str, &Mesh)> = Vec::new();')
    s=once(s,'            chosen.push((st(n), m.clone()));','            chosen.push((n, m));')
    s=once(s,'            chosen.push((st(&sc.last), m.clone()));','            chosen.push((&sc.last, m));')
    s=once(s,'let refs: Vec<(&str, &Mesh)> = chosen.iter().map(|(n, m)| (n.as_str(), m)).collect();',
           'let refs = &chosen;')
    return s


def accelerate_png(s):
    start=s.index('    fn put_rev(&mut self, code: u32, len: u32) {')
    end=s.index('    fn flush(&mut self)',start)
    s=s[:start]+'''    fn put_rev(&mut self, code: u32, len: u32) {
        self.put(code.reverse_bits() >> (32-len),len);
    }
'''+s[end:]
    s=once(s,'    #[inline(never)]\n    fn put(&mut self, bits: u32, count: u32)',
           '    #[inline]\n    fn put(&mut self, bits: u32, count: u32)')
    start=s.index('                let mut l = 0;\n                let maxl = if n - i')
    end=s.index('                if l > best_len {',start)
    s=s[:start]+'''                let maxl = (n-i).min(258);
                let l = match_length(data,cand,i,best_len);
'''+s[end:]
    for k in ('cand','i','k'):
        f='at' if k=='cand' else 'at_mut'
        s=once(s,'(*prev.'+f+'('+k+'))','prev['+k+' & (WINDOW-1)]')
    begin=s.index('pub fn deflate(data: &[u8]) -> Vec<u8> {')
    end=s.index('        let mut best_len = 0usize;',begin)
    s=s[:begin]+'''fn encode_segment(data: &[u8], start:usize, end:usize) -> BitWriter {
    let mut w = BitWriter { out: Vec::with_capacity((end-start)/4+64), acc: 0, n: 0 };
    if start==0 { w.put(1,1); w.put(1,2); }
    let mut head = vec![usize::MAX; WINDOW];
    let mut prev = vec![usize::MAX; WINDOW];
    let n = data.len();
    for k in start.saturating_sub(WINDOW)..start {
        let h = triplet(data,k);
        prev[k & (WINDOW-1)] = head[h];
        head[h] = k;
    }
    let mut i=start;
    while i < end {
'''+s[end:]
    s,n=re.subn(r'let h = \(\(\(.*? & \(\(1 << HB\) - 1\);',
                lambda m:'let h = triplet(data,'+('i' if 'data[i]' in m[0] else 'k')+');',s)
    if n!=2: raise ValueError('Unexpected deflate hash')
    s=once(s,'    lit(&mut w, 256);\n    w.flush();\n    w.out\n}',
           '    debug_assert_eq!(i,end);\n    w\n}')
    start=s.index('fn adler(data: &[u8]) -> u32 {')
    end=s.index('/// RGB or RGBA 8-bit PNG.',start)
    return s[:start]+(HERE/'png.rs').read_text('utf8')+'\n'+s[end:]


def optimize(wd):
    # Reuse the per-fan scratch space. Reset it before every vertex so
    # valence changes and disconnected fans have the same initial state.
    p=wd/'export.rs'
    s=once(p.read_text('utf8'),'    let cos_t = deg(m.smooth).cos();',
           '''    let cos_t = deg(m.smooth).cos();
    let mut root: Vec<usize> = Vec::new();
    let mut sum: Vec<V3> = Vec::new();
    let mut slot: Vec<usize> = Vec::new();''')
    s=once(s,'        let mut root: Vec<usize> = Vec::with_capacity(k);','        root.clear();')
    s=once(s,'        let mut sum = vec![V3::zero(); k];\n        let mut slot = vec![0usize; k];',
           '''        sum.clear();
        sum.resize(k,V3::zero());
        slot.resize(k,0);''')
    p.write_text(accelerate_png(s),'utf8',newline='\n')
    gpu=wd/'render/gpu.rs'
    s=once(gpu.read_text('utf8'),'    light_mode: u32,\n)',
           '    light_mode: u32,\n    session: &mut super::Session,\n)')
    s=once(s,'    let packed_ms = begin.elapsed().as_secs_f64()*1000.0;',
           '    let packed_ms = begin.elapsed().as_secs_f64()*1000.0;\n    session.wait()?;')
    gpu.write_text(s+'\npub(super) fn prepare()->Result<(),String>{winhip::prepare()}\n',
                   'utf8',newline='\n')
    for file,transform in [('lang',model), ('render',render), ('cli',cli)]:
        p=wd/(file+'.rs')
        p.write_text(transform(p.read_text('utf8')),'utf8',newline='\n')
    p=wd/'csg.rs'
    key='pub fn union_all(mut parts: Vec<Mesh>) -> Mesh {'
    csg=once(p.read_text('utf8'),key,key+'\n    if let Some(m)=separated_union(&parts) {return m;}')
    csg=once(csg,'let mut loops = walk_loops(&de, &next, &pts)?;',
             'let loops = walk_loops(&de, &next, &pts)?;')
    p.write_text(csg+'\n'+(HERE/'disjoint.rs').read_text('utf8')+'\n'+(HERE/'through.rs').read_text('utf8'),'utf8',newline='\n')
