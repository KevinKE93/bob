"""Exercise sparse indirect illumination with a bright opening outside the view."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from verify import metrics, pixels

ROOM = """floor = box(6,6,0.1,at=(0,0,-0.05)) | mat(color=(0.72,0.55,0.41),roughness=0.6)
roof = box(6,6,0.1,at=(0,0,3.05)) | mat(color=(0.85,0.85,0.85))
north = box(6,0.1,3,at=(0,2.3,1.5)) | mat(color=(0.81,0.82,0.86))
south = box(6,0.1,3,at=(0,-2.3,1.5)) | mat(color=(0.8,0.8,0.8))
east = box(0.1,6,3,at=(2.3,0,1.5)) | mat(color=(0.82,0.77,0.73))
west = box(0.1,6,3,at=(-2.3,0,1.5)) | cut(box(0.4,1.7,1.4,at=(-2.3,0.5,1.6))) | mat(color=(0.8,0.8,0.8))
ball = sphere(0.4,segs=48,rings=24) | move(-0.55,0.6,0.4) | smooth(45) | mat(color=(0.8,0.3,0.1),roughness=0.3)
bars = box(0.055,0.18,0.5,at=[(0.18+0.22*i,0.62,0.25) for i in range(5)]) | mat(color=(0.22,0.22,0.22))
world(top=(0.60,0.78,1),horizon=(0.9,0.9,1),bottom=(0.65,0.65,0.65),sun=(-1,0,0.45),sun_strength=5,sun_size=1)
camera((0.14,-1.9,1.16),(0,0.82,0.77),fov=42)
render(size=(160,112),spp=COUNT,bounces=7,exposure=1,ground=false,bloom=0,denoise=DN,seed=SEED)
"""


def check(exe,wd):
    target=wd/'room.png'
    def render(mode,spp,seed,denoise=True,quality=False):
        text=ROOM.replace('COUNT',str(spp)).replace('SEED',str(seed)).replace('DN',str(denoise).lower())
        cmd=[exe,'render',mode,'--full','--strict','--scene','--out',target]
        if quality:cmd.append('--quality')
        p=subprocess.run([*cmd,'-'],input=text.encode(),cwd=wd,capture_output=True,timeout=120)
        assert not p.returncode, (p.stdout[-200:],p.stderr[-300:])
        j=json.loads(p.stdout)
        assert j['ok'] and not j['warnings']
        return pixels(target)
    ref=render('--rt',1024,491,False)
    for backend in ['--rt','--gpu']:
        for seed in [31,73]:
            default=metrics(render(backend,24,seed),ref)
            quality=metrics(render(backend,24,seed,True,True),ref)
            assert quality[0] < default[0] and quality[1] > default[1]+0.5, (backend,seed,default,quality)
            print('PASS',backend,seed,'MAE, PSNR',default,'->',quality,flush=True)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as td:
        check(Path(sys.argv[1]).resolve(),Path(td))
