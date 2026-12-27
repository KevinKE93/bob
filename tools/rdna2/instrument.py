"""Keep phase boundaries beside the generated code they describe."""
from pathlib import Path
import shutil

from win64 import once


def instrument(wd):
    shutil.copyfile(Path(__file__).with_name('timing.rs'), wd/'timing.rs')
    path = wd/'main.rs'
    path.write_text(path.read_text('utf8') + '\nmod timing;\n', 'utf8', newline='\n')

    def marks(file, edits):
        path = wd/file
        code = path.read_text('utf8')
        for key, mark in edits:
            code = once(code, key, mark + '\n' + key)
        path.write_text(code, 'utf8', newline='\n')

    start = '    let mut phase = crate::timing::Timer::start();'
    def lap(name):
        return '    phase.lap("'+name+'");'

    marks('cli.rs', [
        ('    let img = render::render(sc, &all, o.gpu,', start),
        ('    for path in &o.renders {', lap('render_call')),
        ('        put_file(&f, &d, k > 0 && !own)?;', '    '+lap('encode')),
        ('        if k == 0 || own {', '    '+lap('write')),
    ])
    marks('render.rs', [
        ('    let t_start = clock();', start),
        ('        (prev.bvh, prev.edges, prev.tex, prev.lo, prev.hi)', '    '+lap('geometry')),
        ('    let bvh = Bvh::build(tris, attrs, gpu);', lap('geometry')),
        ('    let t_bvh = clock() - t_start;', lap('bvh')),
        ('        let result = gpu::render(&ctx,', '    '+lap('scene')),
        ('        let n = tris.len();\n        let mut boxes:', '    '+start),
        ('        let nodes=build_nodes(&boxes,', '    '+lap('bounds')),
        ('        // Free the build temporaries', '    '+lap('sah')),
        ('        let (quads,first) = if gpu {', '    '+lap('reorder')),
        ('        Bvh { pairs, quads, root:', '    '+lap('pairs')),
    ])
    marks('render/gpu.rs', [
        ('    session.wait()?;', start),
        ('    let timing = unsafe {', lap('warm_wait')),
        ('    let mut rgb = Vec::with_capacity(w * h * 3);', start),
        ('    Ok(Image { w, h, rgb, a, stats })', lap('channels')),
    ])
