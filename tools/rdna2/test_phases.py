"""Verify the optional timeline without including a model in the test corpus."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

MODEL = """body = cyl(0.7,1.0,segs=27)
camera((2,-3,1),(0,0,0),fov=33)
render(size=(137,93),spp=3,bounces=4,transparent=true,denoise=false,seed=81)
"""


def check(exe, wd, backend):
    png = wd/'test.png'
    def trial(profile):
        env = os.environ.copy()
        env.pop('BOB_GPU_TIMES', None)
        if profile:
            env['BOB_GPU_TIMES'] = '1'
        result = subprocess.run([exe,'render',backend,'--full','--scene','--strict','--out',png,'-'],
                                cwd=wd,input=MODEL.encode(),capture_output=True,env=env,timeout=90,check=True)
        report = json.loads(result.stdout)
        assert report['ok'] and not report['warnings']
        return png.read_bytes(), result.stderr.decode().splitlines()

    original, quiet = trial(False)
    measured, log = trial(True)
    assert measured == original and not any(line.startswith('gpu-') for line in quiet)
    parsed = [line.split() for line in log if line.startswith('gpu-time ')]
    times = {k: float(t) for _, k, t in parsed}
    assert len(times) == len(parsed)
    for k in ('geometry','bounds','sah','reorder','pairs','bvh','warm_wait','scene','device_module',
              'buffers_and_copy','h2d','trace','post','readback','release','channels','render_call','encode','write'):
        assert 0 <= times[k] < 90000, k
    assert times['bvh'] >= times['sah'] and times['render_call'] >= times['bvh']
    assert times['buffers_and_copy'] >= times['h2d'] + times['alloc'] + times['rt_unpack']
    assert times['alloc'] > 0
    assert (times['rt_unpack'] > 0) == (backend == '--rt')
    transfer, = [l.split() for l in log if l.startswith('gpu-transfer ')]
    assert transfer[1::2] == ['h2d_bytes','d2h_bytes']
    assert int(transfer[2]) > 0 and int(transfer[4]) == 137*93*4
    print('PASS',backend,'timeline, transfer accounting and RGBA equality')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe',type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        for backend in ('--gpu','--rt'):
            check(args.exe.resolve(), Path(tmp), backend)
