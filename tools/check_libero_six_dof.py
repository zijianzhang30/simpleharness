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
work=Path(tempfile.mkdtemp(prefix='six-dof-',dir=dev/'runs'))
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
body=r"""
import simpleharness
assert Path(simpleharness.__file__).resolve().parent.parent == Path(sys.argv[7])
from pyrualean.libero import LiberoRobot
from simpleharness.retrieval import Retrieval
import math, numpy as np

def frame(s):
    a, j = np.asarray(s.approach_axis), np.asarray(s.jaw_axis)
    return np.column_stack((np.cross(j,a),j,a))

def axis(i,a):
    # Independent check from the measured axes; no controller SO(3) utilities.
    c,s = math.cos(a),math.sin(a)
    M=np.eye(3)
    j,k=(i+1)%3,(i+2)%3
    M[j,j]=M[k,k]=c
    M[j,k]=-s
    M[k,j]=s
    return M

def angle(R):
    return math.acos(np.clip((np.trace(R)-1.)/2.,-1.,1.))

kit,daemons=host.boot(cell,output,env_only=True,rpent_root=str(reference.BRIDGE))
try:
    card=host.dump_card(kit,cell,output)
    archive=root/'runs'/read(root/'scores.json')[key]['tag']
    assert read(output/'settled-state.json')==read(archive/'settled-state.json')
    robot=LiberoRobot(play._make_backend(host,kit),ledger=play.Ledger(),primitives='no-vla')
    h=play.ArmToolkit(robot,arm='cells',workspace=output/'workspace',images='none',feedback='pure',max_turns=40)
    h._retrieval=Retrieval("M1",adaptive=False)
    api=h._globals['robo']
    memory=h._globals['memory']
    before=api.state()
    x,y,z=before.eef_pos
    records=[]
    summary=dict(task=key,gpu=gpu,model_calls=0,matched_reset=True,records=records)
    def trial(label,kind,request,axis_index=None,via=(),queued=False):
        s=api.state()
        R=frame(s)
        if kind=='delta':
            goal=np.asarray(s.eef_pos)+request[:3]
            desired=R@axis(axis_index,request[3+axis_index])
        else:
            goal=np.array(request[:3])
            if len(request)==6:
                p,hg,roll=request[3:]
                desired=axis(2,hg)@axis(0,p)@np.diag([1.,-1.,-1.])@axis(2,roll)
        cmd='robo.move('+kind+'='+repr(request)+', via='+repr(via)+')'
        if queued:cmd="robo.move(phases="+repr([[kind,request]])+")"
        resp=h.execute_tool('python',{'code':'t = '+cmd}).result
        assert not resp.get('exception') and not resp.get('error'),str(resp)[:450]
        t=memory.read()
        end=api.state()
        err=float(np.linalg.norm(np.array(end.eef_pos)-goal))
        rec=dict(name=label,status=t.status,preflight=t.preflight,steps=t.steps,mm=round(err*1000,4),target=list(request))
        if len(request)==6:
            final=frame(end)
            angular=angle(desired@final.T)
            rec.update(deg=round(math.degrees(angular),5),
                       approach_change_deg=round(math.degrees(math.acos(np.clip(R[:,2]@final[:,2],-1.,1.))),4),
                       turn_deg=round(math.degrees(angle(R.T@final)),4))
            assert abs(t.orientation_error_rad-angular)<1.e-6, (t.orientation_error_rad,angular)
            assert abs(np.linalg.norm(t.diagnostic.remaining_rotvec_world_rad)-angular)<1.e-6
        records.append(rec)
        summary['ticks']=robot._backend.env_steps()
        (output/'smoke.json').write_text(json.dumps(summary,indent=2))
        print(label,rec['status'],rec['preflight'],rec['mm'],rec.get('deg'),rec['steps'],flush=True)
        assert t.ok and t.preflight=='verified' and err<=t.tolerance_m and t.steps>0,rec
        if len(request)==6:assert angular<=t.orientation_tolerance_rad<=.05,rec
        if axis_index==2:assert rec['approach_change_deg']<3,rec
    trial('legacy3','pose',[x+.04,y,z-.03])
    trial('legacy5','pose',[x+.07,y,z-.04,0.,.09])
    trial('down','pose',[x+.09,y,z-.045,0.,0.,0.])
    trial('local_Y','delta',[0.,0.,0.,0.,.17,0.],1)
    trial('local_X','delta',[0.,0.,0.,.19,0.,0.],0)
    trial('tilted_roll_30','delta',[0.,0.,0.,0.,0.,math.pi/6],2,queued=True)
    trial('reverse_roll_30','delta',[0.,0.,0.,0.,0.,-math.pi/6],2)
    trial('combined','pose',[x+.13,y+.04,z-.065,.25,.38,-.13])
    trial('blended','pose',[x+.17,y+.06,z-.075,.25,.38,.22],
           via=[[x+.15,y+.05,z-.070,.25,.38,.05]])
    trial('fine_roll_1','delta',[0.,0.,0.,0.,0.,math.radians(1.)],2)
    trial('tilted_roll_60','delta',[0.,0.,0.,0.,0.,math.pi/3],2)
    ev=[json.loads(line) for line in (output/'events.jsonl').read_text().splitlines()]
    summary['crossings']=[v for t in ev if t['event']=='progress' for v in t.get('crossings',())]
    assert summary['ticks']==sum(v['steps'] for v in records) and len(summary['crossings'])==1
    (output/'smoke.json').write_text(json.dumps(summary,indent=2))
finally:
    stop_all(kit,daemons)
"""
payload_src="__file__='episode.py'\nimport sys\nsys.path.insert(0,sys.argv[7])\nimport simpleharness\n"+prefix+body
compile(payload_src,'smoke','exec')
for kind in ['panda']:
    run=work/kind
    run.mkdir()
    out=run/(key+'__00')
    log=run/'run.log'
    env=dict(os.environ,SIMPLEHARNESS_SESSION_PROXY='http://127.0.0.1:1',PYTHONDONTWRITEBYTECODE='1')
    with log.open('x') as dst:
        res=subprocess.run([sys.executable,'-B','-u','-c',payload_src,str(out),'libero_10_task_t9','10','A',str(gpu),kind,str(dev)],env=env,cwd=r,stdout=dst,stderr=subprocess.STDOUT,timeout=105)
    if res.returncode:print(log.read_text()[-1150:]);sys.exit(res.returncode)
    print(log.read_text()[-560:],flush=True)
    (work/'checked.json').write_bytes((out/'smoke.json').read_bytes())
fd.close()
print('PASS',flush=True)
