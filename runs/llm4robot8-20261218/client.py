import sys,os,json,hashlib,runpy
from pathlib import Path
from threading import Event
from time import monotonic
repo=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(repo))
from simpleharness.codex_stream import CodexPlanner

def planner(path,model,prompt):
    lab=repo.parent/'libero-cross-task-scaling-20261204'
    run=lab/'simpleharness-sol62-6dof-validation38-x6dsbced'
    guard=run/'guard.py'
    assert hashlib.sha256(guard.read_bytes()).hexdigest()==json.loads((run/'freeze.json').read_bytes())['guard.py']
    profile=runpy.run_path(str(guard))['checked_profile']()
    return CodexPlanner(prompt,path/'workspace',model,dict(os.environ,CODEX_HOME=str(profile)),binary=str(lab/'bin/codex'))

if __name__=='__main__':
    p=planner(Path(__file__).parent/'probe',sys.argv[1],'Simulation connectivity test. Reply with OK only.')
    try:
        print(''.join(p(('Check',[]),Event(),monotonic()+60)))
    finally:
        p.close()
