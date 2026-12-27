"""Produce independent frozen start states for the registered queue on eight GPUs."""
from concurrent.futures import ThreadPoolExecutor
import json,os
from pathlib import Path
import subprocess,sys,tempfile
root=Path(sys.argv[1]).resolve()
repo=Path(__file__).resolve().parents[1]
if len(sys.argv)>2:
    sys.path.insert(0,str(repo))
    from experiments.robosuite_pair import LAB
    sys.path.insert(0,str(LAB))
    import baseline
    sys.path[:0]=[str(p) for p in baseline.PYPATH]
    sys.path.insert(0,str(repo))
    from simpleharness.adapters.robosuite.native_full import PandaWorld
    for item in sys.argv[2:]:
        task,seed=item.split(':')
        dest=root/'layouts'/f'{task}-s{seed}'
        if (dest/'initial.json').is_file(): continue
        with tempfile.TemporaryDirectory(dir=root/'layouts') as scratch:
            staging=Path(scratch)/'snapshot'
            try:
                world=PandaWorld(task,int(seed),staging)
                world.close()
                staging.rename(dest)
            except Exception as exc:
                print(f'Layout failed {item}: {type(exc).__name__}: {exc}',flush=True)
    sys.exit()
p=json.loads((root/'protocol.json').read_text())
(root/'layouts').mkdir(exist_ok=True)
jobs=[task+':'+str(seed) for seed in p['seeds'] for task in p['dual']+p['single']]
def lane(gpu):
    env=dict(os.environ,MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',MUJOCO_EGL_DEVICE_ID=str(gpu),OMP_NUM_THREADS='1',
             OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0')
    with (root/f'layouts-gpu{gpu}.log').open('a') as log:
        subprocess.run([sys.executable,'-Bu',__file__,str(root),*jobs[gpu::8]],env=env,stdout=log,stderr=log,check=True)
with ThreadPoolExecutor(max_workers=8) as pool:
    list(pool.map(lane,range(8)))
print('Archived',len(list((root/'layouts').glob('*/initial.json'))),'of',len(jobs),'layouts',flush=True)
