import simpleharness
dev=Path(sys.argv[7])
assert Path(simpleharness.__file__).resolve().parent.parent==dev
sys.path.insert(0,str(dev/'tools'))
from duplex_libero import run_policy,FORMAT
from pyrualean.libero import LiberoRobot
from simpleharness.retrieval import Retrieval
from simpleharness import codex_stream
from types import SimpleNamespace
assert plan['service_tier']=='default' and plan['reasoning_effort']=='high' and plan['model']=='gpt-6.2-sol'
assert plan['turns']==40 and task['control']==520
def event(what,**kwargs):
    with (output/'transport.jsonl').open('a') as f:
        f.write(json.dumps(dict(kind=what,at=time.monotonic(),**kwargs),allow_nan=False)+'\n')
def configured(cmd,*args,**kw):
    assert cmd[1]=='app-server'
    cmd=cmd+['-c','service_tier="default"','-c','model_provider="openai_https"','-c',reference.PROVIDER]
    return real_subprocess.Popen(cmd,*args,**kw)
import subprocess as real_subprocess
# Use the approved HTTPS provider and account of the comparison run for the planner subprocess only.
codex_stream.subprocess=SimpleNamespace(Popen=configured,PIPE=real_subprocess.PIPE,TimeoutExpired=real_subprocess.TimeoutExpired)
class Measured(codex_stream.CodexPlanner):
    counter=0
    def _rpc(self,method,params):
        if method in ('thread/start','turn/start'):
            params=dict(params,serviceTier='default')
        if method=='thread/start':
            params['modelProvider']='openai_https'
        data=super()._rpc(method,params)
        if method=='thread/start':
            assert data['model']==MODEL and data.get('serviceTier') in (None,'default')
            event('session',model=data['model'],tier=data.get('serviceTier'),requested='default',effort='high')
        return data
    def _receive(self):
        m=super()._receive()
        p=m.get('params') or {}
        if m.get('method')=='item/agentMessage/delta':
            self.deltas+=1
            if self.deltas==1:event('first_delta',n=self.counter)
            self.last_delta=time.monotonic()
        if m.get('method')=='turn/completed':
            event('turn_completed',n=self.counter,status=p['turn']['status'])
        return m
    def __call__(self,snapshot,cancel,deadline):
        self.counter+=1
        self.deltas=0
        self.last_delta=None
        current=json.loads(snapshot[0])
        event('request',n=self.counter,mode=current['mode'],state_step=current['state']['step'])
        count=0
        first_line=False
        try:
            for chunk in super().__call__(snapshot,cancel,min(time.monotonic()+240,deadline)):
                if not first_line and '\n' in chunk:
                    first_line=True
                    event('first_line',n=self.counter)
                count+=len(chunk)
                yield chunk
        finally:
            event('response',n=self.counter,deltas=self.deltas,last_delta=self.last_delta,
                  characters=count,cancelled=cancel.is_set())
started=time.monotonic()
kit,daemons=host.boot(cell,output,env_only=True,rpent_root=str(reference.BRIDGE))
ledger=play.Ledger()
result=dict(status='invalid',model=MODEL,tier='default',effort='high',task=key,seed=seed,gpu=gpu,skill=False,
            budget=task['control'],turns=plan['turns'])
planner=None
policy_start=None
robot=None
try:
    card=host.dump_card(kit,cell,output)
    archive=root/'runs'/read(root/'scores.json')[key]['tag']
    assert read(output/'settled-state.json')==read(archive/'settled-state.json')
    result['same_initial_state']=True
    # Verify the control prompt against the frozen archive before applying the data format.
    guide=build_prompt('cells',card).replace('40 Python calls,','38 planning turns,')+FORMAT
    from simpleharness.so3 import SIX_DOF_HINT
    guide=guide.replace(FORMAT,SIX_DOF_HINT+FORMAT)
    (output/'prompt.txt').write_text(guide)
    robot=LiberoRobot(play._make_backend(host,kit),ledger=ledger,primitives='no-vla')
    toolkit=play.ArmToolkit(robot,arm='cells',workspace=output/'workspace',images='none',feedback='pure',max_turns=40)
    toolkit._retrieval=Retrieval('M1',adaptive=False)
    step=tools.LiberoPrimitives._step_env
    last_tick=None
    def timed_step(driver,*args,**kw):
        global last_tick
        i=toolkit._cell_index
        if i!=last_tick:
            event('first_tick',cell=i)
            last_tick=i
        return step(driver,*args,**kw)
    tools.LiberoPrimitives._step_env=timed_step
    env=play._agent_environment(codex_home=str(checked_profile()),api_key_env=None)
    assert Path(env['CODEX_HOME']).resolve()==checked_profile()
    planner=Measured(guide,output/'workspace',MODEL,env,binary=str(reference.baseline.CODEX),effort='high')
    policy_start=time.monotonic()
    event('ready',setup_s=policy_start-started)
    result['live_turn_limit']=38
    outcome=run_policy(toolkit,planner,seconds=plan['seconds'],turns=38)
    result['policy_s']=time.monotonic()-policy_start
    result.update(outcome)
    result.update(status='completed',environment_success=bool(robot._backend.solved()))
except BaseException as exc:
    result['error_type']=type(exc).__name__
    raise
finally:
    if planner is not None:
        planner.close()
        result['model_requests']=planner.counter
    if robot is not None:
        result['control_steps']=robot._backend.env_steps()
    if policy_start:result.setdefault('policy_s',time.monotonic()-policy_start)
    result['total_s']=time.monotonic()-started
    write(output/'result.json',result)
    ledger.write_jsonl(output/'calls.jsonl')
    stop_all(kit,daemons)
    print('RESULT',json.dumps(result),flush=True)
