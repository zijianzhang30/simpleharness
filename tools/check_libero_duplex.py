import os,sys,json,time,tempfile,fcntl,subprocess,hashlib
from pathlib import Path
os.umask(0o077)
dev=Path(__file__).resolve().parent
dev=dev.parent
base=dev.parent/'libero-cross-task-scaling-20261204'
sys.path.insert(0,str(base))
r=base/'simpleharness-sol62-high-default-evidence-weak40-20261216'
for k,h in json.loads((r/'freeze.json').read_bytes()).items():
    assert hashlib.sha256((r/k).read_bytes()).hexdigest()==h
(dev/'runs').mkdir(exist_ok=True)
work=Path(tempfile.mkdtemp(prefix='check-',dir=dev/'runs'))
print(work, flush=True)
import baseline
for device in sorted(baseline.device_inventory(),key=lambda d:-d['free_mib']):
    gpu=device['index']
    if gpu not in range(8) or device['mig']!='Disabled' or device['free_mib']<8500 or device['utilization_percent']>85:continue
    fd=(baseline.ROOT/'config'/f'gpu{gpu}.lock').open('a')
    try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:fd.close();continue
    break
else:raise RuntimeError("No compatible device")
print('gpu',gpu,flush=True)
key='libero_10_task_t9_s10_dualauto'
prefix=(r/'episode.py').read_text().split('class Monitored(')[0]
assert 'play.play_episode(' not in prefix and 'play.ArmToolkit = toolkit_for' in prefix
body="""
import simpleharness
assert Path(simpleharness.__file__).resolve().parent.parent==Path(sys.argv[7]), simpleharness.__file__
sys.path.insert(0,str(Path(sys.argv[7])/'tools'))
from duplex_libero import run_policy
from threading import Event
from pyrualean.libero import LiberoRobot
from simpleharness.retrieval import Retrieval
tick=Event()
clocks={}
ts=time.monotonic
step=tools.LiberoPrimitives._step_env
def first_tick(self,*a,**kw):
    clocks.setdefault('first_tick',ts())
    tick.set()
    return step(self,*a,**kw)
tools.LiberoPrimitives._step_env=first_tick
kind=sys.argv[6]
kit,daemons=host.boot(cell,output,env_only=True,rpent_root=str(reference.BRIDGE))
try:
    card=host.dump_card(kit,cell,output)
    archive=root/'runs'/read(root/'scores.json')[key]['tag']
    assert read(output/'settled-state.json')==read(archive/'settled-state.json')
    robot=LiberoRobot(play._make_backend(host,kit),ledger=play.Ledger(),primitives='no-vla')
    h=play.ArmToolkit(robot,arm='cells',workspace=output/'workspace',images='none',feedback='pure',max_turns=12)
    h._retrieval=Retrieval("M1",adaptive=False)
    origin=h._globals['robo'].state().eef_pos
    def point(f):return [origin[0]+.18*f,origin[1]-.04*f,origin[2]-.05*f]
    def row(i,cmd):return json.dumps([i,cmd])+'\\n'
    flights=[point(x) for x in (.5,.75,1.)]
    def source(snapshot,cancel,deadline):
        state,images=snapshot
        assert len(images)>=2 and all(isinstance(im,bytes) for im in images)
        snap=json.loads(state)
        if snap['mode']=='IN_FLIGHT':
            clocks['draft_start']=ts()
            time.sleep(.12)
            clocks['draft_end']=ts()
            yield row(0,["fly",[point(1.2)]])
        elif snap['state']['step']==0:
            if kind=="duplex":
                yield row(0,["pose",point(.25)])
                assert tick.wait(10)
                clocks['second_row']=ts()
                yield row(1,["fly",flights])
            else:
                yield ''.join(row(i,['pose',q]) for i,q in enumerate([point(.25),*flights,point(1.2)]))
        elif snap['last_status']=='cell':
            assert 'stdout' in snap['cell']['result'],snap['cell']['result'][:180]
            yield row(0,['finish'])
        else:
            yield row(0,['cell','print(robo.state().step)'])
    result=run_policy(h,source,turns=5,seconds=40,prefetch=kind=="duplex")
    ev=[json.loads(line) for line in (output/'events.jsonl').read_text().splitlines()]
    from math import dist
    info=dict(kind=kind,model_calls=0,gpu=int(sys.argv[5]),**result,
              endpoint_mm=round(1000*dist(h._globals['robo'].state().eef_pos,point(1.2)),3),
              first_tick_before_second_row='second_row' in clocks and clocks['first_tick']<clocks['second_row'],
              transitions=[(t['status'],t['steps'])for t in ev if t['event']=='transition'],
              crossings=[x for t in ev if t['event']=='progress' for x in t.get('crossings',[])],
              overlap=[x['overlap_s'] for x in ev if x['event']=='handoff'],
              in_motion=[t['start']<clocks['draft_end'] and t['end']>clocks['draft_start'] for t in ev if t['event']=='dispatch' and t['action']=='fly' and 'draft_end' in clocks],
              plans=[t['status'] for t in ev if t['event']=='planner'])
    assert info['steps']==sum(v for _,v in info['transitions'])
    (output/'smoke.json').write_text(json.dumps(info))
finally:
    stop_all(kit,daemons)
"""
payload_src="__file__='episode.py'\nimport sys\nsys.path.insert(0,sys.argv[7])\nimport simpleharness\n"+prefix+body
compile(payload_src,'smoke','exec')
for kind in ['duplex','separate']:
    run=work/kind
    run.mkdir()
    out=run/(key+'__00')
    log=run/'run.log'
    env=dict(os.environ,SIMPLEHARNESS_SESSION_PROXY='http://127.0.0.1:1',PYTHONDONTWRITEBYTECODE='1')
    with log.open('x') as dst:
        res=subprocess.run([sys.executable,'-B','-u','-c',payload_src,str(out),'libero_10_task_t9','10','A',str(gpu),kind,str(dev)],env=env,cwd=r,stdout=dst,stderr=subprocess.STDOUT,timeout=105)
    if res.returncode:print(log.read_text()[-1150:]);sys.exit(res.returncode)
    print((out/'smoke.json').read_text(),flush=True)
fd.close()
checks=[json.loads(f.read_bytes()) for f in work.glob('*/*__00/smoke.json')]
a,b=sorted(checks,key=lambda x:x['kind'],reverse=True)
assert len(a['transitions'])==5 and len(b['transitions'])==3
assert all(t=='reached' for t,n in a['transitions']+b['transitions'])
assert b['first_tick_before_second_row'] and max(b['overlap'])>0 and any(b['in_motion'])
assert a['endpoint_mm']<=12 and b['endpoint_mm']<=12
assert len(b['crossings'])==2 and all(x[1]<.012 and x[3]>0 for x in b['crossings'])
assert b['steps']<a['steps']
(work/'checked.json').write_text(json.dumps(dict(separate=a,duplex=b),indent=2))
print('PASS')
