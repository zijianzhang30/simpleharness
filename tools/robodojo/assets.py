"""Only schedule layouts after the files are verified against the pinned Hub tree."""
from pathlib import Path
import json
import hashlib
import time

meta=json.loads(Path('meta.json').read_text())
deps=json.loads(Path('deps.json').read_text())
bench=Path('bench')
verified=set()
for key,items in deps.items():
    task,lid=Path(key).stem.rsplit('_',1)
    if task=='imitate_sorting_sequence':
        items.append(f'Assets/Traj/RoboDojo/{task}/{Path(key).parent.name}/{lid}.pkl')
    elif task in ('play_tic_tac_toe','make_kong'):
        items.extend(f for f in meta if f.startswith(f'Assets/Traj/RoboDojo/{task}/'))


def check(path):
    if path in verified:
        return True
    f=bench/path
    if not f.is_file():
        return False
    size,sha,git=meta[path]
    h=hashlib.sha256() if sha else hashlib.sha1(f'blob {size}\0'.encode())
    with f.open('rb') as stream:
        for b in iter(lambda:stream.read(2**20),b''):
            h.update(b)
    if h.hexdigest()!=(sha or git):
        return False
    verified.add(path)
    return True


while True:
    ready={}
    for path,items in deps.items():
        if all(map(check,items)):
            ready[path]=hashlib.sha256((bench/path).read_bytes()).hexdigest()
    Path('ready.tmp').write_text(json.dumps(ready))
    Path('ready.tmp').replace('ready.json')
    print(time.ctime(),len(ready),len(verified),flush=True)
    if len(ready)==len(deps):
        break
    time.sleep(35)
