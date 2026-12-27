"""Both traversal paths must implement quality mode on real hardware."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile

from verify import metrics, pixels

SCENE = """globe = sphere(0.73) | mat(color=(0.6,0.36,0.1),metallic=0.55,roughness=0.27)
lamp = box(0.4,0.1,0.7,at=(0,0.8,0.7)) | mat(emissive=(0.8,0.6,0.75),emission=2)
light("area",at=(-1,-2,3),look=(0,0,0),size=1,power=32)
light("area",at=(2,-2,1),look=(0,0,0),size=0.6,power=21)
camera((1,-3,1),(0,0,0),fov=45)
render(size=(127,83),bounces=6,transparent=true,ground=false,denoise=DN,bloom=0,seed=142)
"""


def test(exe, wd):
    image = wd/'result.png'
    def render(mode, spp, denoise, *extra, fail=False):
        cmd = [exe,'render','--strict','--scene','--full',mode,'--out',image,
               '--spp',str(spp),'--quality',*extra,'-']
        data = SCENE.replace('DN',str(denoise).lower()).encode()
        q = subprocess.run(cmd,input=data,capture_output=True,cwd=wd,timeout=90)
        if fail:
            assert q.returncode and b'--quality requires' in q.stderr
            return
        assert not q.returncode, q.stderr
        j = json.loads(q.stdout)
        assert not j['warnings'] and j['ok']
        assert 'light_mode=full quality=on' in j['render'] and f'spp={spp} ' in j['render']
        return pixels(image,True)
    render('--cpu',7,False,fail=True)
    render('--rt',7,False,'--light-mode','preview',fail=True)
    render('--gpu',7,False,'--light-mode','balanced',fail=True)
    for spp in (1,7,24,64,79,128):
        first = None
        for backend in ('--gpu','--rt'):
            a = render(backend,spp,False)
            b = render(backend,spp,True)
            assert len(a)==len(b)==127*83*4
            assert a[3::4]==b[3::4] and max(a[3::4])==255 and min(a[3::4])==0
            if spp==24:
                assert a!=b and b==render(backend,spp,True,'--light-mode','full')
            if first is None:
                first = b
            else:
                mae,psnr = metrics(first,b)
                assert mae<2.0 and psnr>30, (spp,mae,psnr)
        print('PASS quality, HIP / RT, coverage, spp',spp,flush=True)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        test(Path(sys.argv[1]).resolve(),Path(tmp))
