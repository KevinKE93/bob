"""Compare decoded images with the pre-pipeline executable on the same GPU."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from verify import pixels


def scene():
    # Enough triangles for parallel SAH and normal generation, dissimilar
    # fan sizes, sparse emitters, coincident centroids and an isolated box.
    parts = []
    for i in range(17):
        x, y = i % 5 - 2, i // 5 - 1
        mat = ('emissive=(1,0.6,0.05),emission=2' if i in (2,6,10)
               else f'color=(0.2,0.5,{0.1+i/25}),roughness=0.21')
        parts.append(f'p{i} = sphere(0.44,segs={54+i},rings=32) | move({x},{y},0) | mat({mat})')
    parts.extend([
        'base = box(6,5,0.2,at=(0,0,-0.6)) | mat(color=(0.6,0.6,0.6))',
        'island = box(0.1,0.1,0.1,at=(90,0,0))',
        'stack = [box(1,1,1,at=(12,0,0)) for i in range(22)]',
        'camera((2,-7,5),(0,0,0),fov=42)',
        'render(size=(163,107),spp=9,bounces=5,denoise=false,ground=false,seed=271)',
    ])
    return '\n'.join(parts).encode()


def main(old, new):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        image = folder/'scene.png'
        def draw(exe, backend):
            p = subprocess.run([exe,'render','--strict','--scene','--full',backend,'--out',image,'-'],
                               input=scene(),cwd=folder,capture_output=True,timeout=90)
            assert p.returncode == 0, (p.stdout[-400:],p.stderr[-400:])
            report = json.loads(p.stdout)
            assert report['ok'] and not report['warnings'], report.get('warnings')
            return pixels(image)
        for backend in ('--cpu','--gpu','--rt'):
            expected = draw(old,backend)
            assert expected == draw(new,backend) == draw(new,backend), backend
            print('PASS',backend,'parallel scene, stable material and emitter ordering')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('original',type=Path)
    parser.add_argument('candidate',type=Path)
    args = parser.parse_args()
    main(args.original.resolve(),args.candidate.resolve())
