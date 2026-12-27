"""Eight GPU workers for registered formal slots, enabled per validated method/task."""
from concurrent.futures import ThreadPoolExecutor
import csv,fcntl,hashlib,json,os,sqlite3,subprocess,sys,time
from pathlib import Path
import shutil

_sibling_python=Path(__file__).resolve().parents[2]/'openpi/.venv/bin/python'
PY=Path(os.environ.get('ROBOSUITE_PYTHON',_sibling_python if _sibling_python.is_file() else sys.executable))
def dig(folder):
    h=hashlib.sha256()
    for p in sorted(folder.rglob('*')):
        if not p.is_file() or '__pycache__' in p.parts or p.suffix in ('.pyc','.pyo') or p.name=='release.json':continue
        h.update(str(p.relative_to(folder)).encode()+b'\0'+p.read_bytes())
    return h.hexdigest()
def enable(root,method,embodiment,ready):
    if not ready:raise ValueError('Specify verified tasks')
    proto=json.loads((root/'protocol.json').read_text())
    if set(ready)-set(proto[embodiment]):raise ValueError('Embodiment mismatch')
    from experiments.robosuite_full_episode import source_digest
    src=Path(os.environ.get('ROBOSUITE_METHOD_SOURCE',root/'method-base')).resolve()
    entry=Path(__file__).with_name('robosuite_full_episode.py')
    expected=source_digest(src,entry)
    rr=[json.loads(f.read_text()) for f in (root/'devchecks').glob('*/receipt.json')]
    for task in ready:
        if not any(v['task']==task and v['method']==method and v['check'] and v['step']>0 and v.get('source_sha256')==expected for v in rr):
            raise ValueError('A native actuator preflight is missing for '+task)
    suffix=os.environ.get('ROBOSUITE_RELEASE_TAG',f'{method}-{embodiment}')
    if not suffix or Path(suffix).name!=suffix or suffix in ('.','..'):
        raise ValueError('Expected a release name')
    release=root/'releases'/suffix
    release.parent.mkdir(exist_ok=True)
    if not release.exists():
        stage=release.with_name(release.name+'.building')
        shutil.copytree(src,stage,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        shutil.copy2(entry,stage/'entry.py')
        if dig(stage)!=expected:
            raise ValueError('Preflight source changed during packaging')
        (stage/'release.json').write_text(json.dumps({'method':method,'embodiment':embodiment,'sha256':dig(stage)},indent=2))
        stage.rename(release)
    manifest=json.loads((release/'release.json').read_text())
    if (manifest['method'],manifest['embodiment'],manifest['sha256'],dig(release)) != (method,embodiment,expected,expected):
        raise ValueError('Existing release differs from the preflight. Use a new ROBOSUITE_RELEASE_TAG')
    with sqlite3.connect(root/'queue.sqlite3',timeout=30) as db:
        db.execute('CREATE TABLE IF NOT EXISTS releases (method TEXT, task TEXT, name TEXT NOT NULL, PRIMARY KEY(method,task))')
        db.executemany('INSERT OR REPLACE INTO releases(method,task,name) VALUES(?,?,?)',[(method,t,suffix) for t in ready])
        db.executemany("UPDATE jobs SET state='queued' WHERE task=? AND method=? AND state IN ('pending_adapter','paused_for_upgrade')",[(t,method) for t in ready])
        print(db.execute('SELECT state,count(*) FROM jobs GROUP BY state').fetchall())
def primary(root,gpu):
    db=sqlite3.connect(root/'queue.sqlite3',timeout=60,isolation_level=None)
    while True:
        db.execute('BEGIN IMMEDIATE')
        row=db.execute("SELECT embodiment,task,seed,method,attempt FROM jobs WHERE state='queued' ORDER BY seed,task,method LIMIT 1").fetchone()
        if row is None:
            remain=db.execute("SELECT count(*) FROM jobs WHERE state IN ('pending_adapter','queued','running')").fetchone()[0]
            db.execute('COMMIT')
            if not remain:break
            time.sleep(4);continue
        emb,task,seed,method,attempt=row
        profile=db.execute('SELECT name FROM releases WHERE method=? AND task=?',(method,task)).fetchone()
        release=root/'releases'/(profile[0] if profile else f'{method}-{emb}')
        manifest=json.loads((release/'release.json').read_text())
        key=(task,seed,method)
        dir=root/'episodes'/f'{task}-s{seed}-{method}-a{attempt+1:02d}'
        if dir.exists() or dir.with_suffix('.log').exists():
            db.execute("UPDATE jobs SET state='needs_review' WHERE task=? AND seed=? AND method=?",key)
            db.execute('COMMIT');continue
        db.execute("UPDATE jobs SET state='running',attempt=attempt+1 WHERE task=? AND seed=? AND method=?",key)
        db.execute('COMMIT')
        env=dict(os.environ,ROBOSUITE_METHOD_SOURCE=str(release),MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',
                 MUJOCO_EGL_DEVICE_ID=str(gpu),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                 PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1')
        cmd=[str(PY),'-Bu',str(release/'entry.py'),str(root),task,str(seed),method,str(dir)]
        try:
            if method=='hexashell':
                samfile=root/'sam3-endpoint.txt'
                cmd+=['--sam3',samfile.read_text().strip()]
            if (manifest['method'],manifest['embodiment'],manifest['sha256']) != (method,emb,dig(release)):
                raise RuntimeError('Formal release changed.')
            with dir.with_suffix('.log').open('xb') as f:
                sub=subprocess.run(cmd,stdout=f,stderr=f,env=env,timeout=7500)
            receipt=dir/'receipt.json'
            r=json.loads(receipt.read_text())
            native=json.loads((root/'layouts'/f'{task}-s{seed}'/'initial.json').read_text())
            if (sub.returncode or r['release_sha256']!=manifest['sha256'] or r['check']
                or r['model_service']['service_tier']!='priority' or any(
                    r[name]!=native[name] for name in ('state_sha256','model_sha256','cameras_sha256','presented_rgb_sha256'))
                or (r['task'],r['seed'],r['method'])!=key):raise ValueError('Formal receipt failed validation')
            state='done';location=str(receipt.relative_to(root))
        except Exception:
            state='needs_review';location=None
        db.execute("UPDATE jobs SET state=?,receipt=? WHERE task=? AND seed=? AND method=?",(state,location,*key))
    db.close()
def run(root):
    sys.path.insert(0,str(Path.cwd()))
    from experiments.dojo_batch import planner_route
    route=planner_route(Path('runs/robodojo-shared-grip-settle-20261222'))
    if not route: raise RuntimeError('Established planner route unavailable')
    os.environ.update(route)
    os.environ.update(NO_PROXY='127.0.0.1,localhost',no_proxy='127.0.0.1,localhost')
    (root/'episodes').mkdir(exist_ok=True)
    with (root/'scheduler.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(lambda i:primary(root,i),range(8)))
if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    root=Path(sys.argv[2]).resolve()
    if sys.argv[1]=='enable':enable(root,sys.argv[3],sys.argv[4],sys.argv[5:])
    elif sys.argv[1]=='run':run(root)
    else:raise ValueError('Unknown command')
