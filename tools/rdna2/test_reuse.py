"""Render camera, lighting and moving-mesh sequences with and without reuse."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

SCENE = """ball = sphere(0.68,segs=72,rings=36) | move(DX,0,0.6) | smooth(ANGLE) | mat(color=(0.2+0.1*frame,0.5,0.6),roughness=0.23)
pad = box(1.1,0.3,0.1,at=(0.4,0,0.05)) | mat(emissive=(0.1,0.7,0.4),emission=frame)
light("area",at=(3,-2,3),look=(0,0,0),size=2,power=75+20*frame)
camera((0.5*frame,-3,2),(0,0,0.6),fov=47)
render(size=(163,101),spp=5,frames=3,ground=true,bounces=4,round=RAD,seed=79)
"""


def check(exe, folder, backend, mode, flags=()):
    code = SCENE.replace('DX','0.17*frame' if mode=='position' else '0')
    code = code.replace('ANGLE','10+frame' if mode=='normals' else '10')
    code = code.replace('RAD','0.01*frame' if mode=='edges' else '0')
    if mode=='rig':
        # With one explicit light, studio toggles between full sampling
        # and the requested four-light module, then back again.
        code=code.replace('ground=true','ground=true,studio=frame==1')
    if mode=='topology':
        code=code.replace('segs=72','segs=72+frame')
    def sequence(disabled):
        env = dict(os.environ,BOB_GPU_TIMES='1')
        env.pop('BOB_NO_REUSE',None)
        if disabled:
            env['BOB_NO_REUSE'] = '1'
        prefix = 'off' if disabled else 'on'
        dest = folder/(prefix+'.png')
        q = subprocess.run([exe,'render','--strict','--full','--scene',backend,*flags,'--out',dest,'-'],
                           cwd=folder,env=env,input=code.encode(),capture_output=True,timeout=120)
        assert not q.returncode,(q.stdout[-420:],q.stderr[-420:])
        out = json.loads(q.stdout)
        assert out['ok'] and not out['warnings']
        log = q.stderr.decode('utf8','replace')
        counts = [int(v) for v in re.findall(r'h2d_bytes (\d+)',log)]
        assert len(counts)==3
        status = 'off' if disabled else ('hit' if mode in ('static','rig') else 'miss')
        assert 'geometry_cache='+status in out['render'],out['render']
        assert log.count('gpu-time sah ') == (1 if status=='hit' else 3)
        pngs = [p.read_bytes() for p in sorted(folder.glob(prefix+'_*.png'))]
        assert len(pngs)==3 and len(set(pngs))==3
        return counts,pngs
    full,uncached = sequence(True)
    copied,actual = sequence(False)
    assert actual == uncached
    if mode in ('static','rig'):
        assert copied[0]==full[0] and max(copied[1:]) < min(full[1:])//10
    else:
        assert copied==full
    print('PASS',backend,*flags,mode,full,'->',copied,flush=True)


if __name__=='__main__':
    exe = Path(sys.argv[1]).resolve()
    for backend in ('--rt','--gpu'):
        for mode in ('static','position','normals','edges','topology'):
            with tempfile.TemporaryDirectory() as tmp:
                check(exe,Path(tmp),backend,mode)
        with tempfile.TemporaryDirectory() as tmp:
            check(exe,Path(tmp),backend,'static',['--quality'])
        for sampler in ('balanced','preview'):
            with tempfile.TemporaryDirectory() as tmp:
                check(exe,Path(tmp),backend,'rig',['--light-mode',sampler])
