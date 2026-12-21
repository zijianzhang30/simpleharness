"""HexaShell public RoboDojo agent track, one seed only."""
import hashlib
import json
from pathlib import Path
import sys


def manifest(seed,base):
    dims=json.loads(Path(__file__).with_name('tasks.json').read_text())
    tasks=[(k,t) for k,g in dims.items() for t in g]
    tasks.sort(key=lambda p:p[1]!='stack_blocks')
    for i in range(10):
        for dimension,task in tasks:
            gen=dimension=='Generalization'
            layout=10+(i%5 if gen else i)
            variant=task+('_random' if gen and i>=5 else '')
            path=base/'Eval_Layout/RoboDojo/arx_x5'/str(seed)/f'{variant}_{layout}.json'
            yield dict(task=variant,base_task=task,dimension=dimension,seed=seed,layout=layout,
                       layout_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__=='__main__':
    jobs=list(manifest(int(sys.argv[1]),Path(sys.argv[2])))
    assert len({(j['task'],j['layout']) for j in jobs})==340
    print(json.dumps(jobs,indent=2))
