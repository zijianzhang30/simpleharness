"""robosuite session for a frozen upstream HexaShell Episode, Kernel and tool loop."""
import functools
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import threading

from hexashell.kernel.host import CallFailed, Kernel
from hexashell.runtime import episode as runtime
from hexashell.runtime.session import Session
from .environment import CAMS, TASKS
from .policy import GUIDE, MODEL, profile, record_service


class TwoArmSession(Session):
    bench='robosuite'
    proxy='hexashell.benches.robosuite_proxy'
    deadline_budgets=1

    def __init__(self,native):
        super().__init__({'task_name':native.task,'eval_seed':native.seed})
        self.native=native

    def open(self,settings,rec,attach):
        self.attach=attach
        self.perception=True

    @property
    def step(self): return self.native.step
    @property
    def step_limit(self): return self.native.env.horizon
    @property
    def instruction(self): return TASKS[self.native.task]
    @property
    def over(self): return self.native.over
    @property
    def verdict(self):
        return dict(success=self.native.passed,step=self.step,step_limit=self.step_limit)
    def conclude(self,timeout_s): return self.verdict
    def over_text(self): return 'The native episode has ended.'

    def frames(self): return dict(zip(CAMS,self.native.capture()))
    def start_pictures(self): return list(self.frames().items())

    def card(self,settings):
        return self.instruction+'\nInitial proprioception: '+json.dumps(self.native.state()), {'skills':False}

    def dispatch(self,name,args,kwargs):
        if kwargs: raise CallFailed('ValueError','Expected positional RPC arguments.')
        if name=='look':
            for cam,rgb in self.frames().items():
                self.attach(cam,rgb,f'{cam} at step {self.step}')
            return list(CAMS)
        try: return self.native.dispatch(name,list(args))
        except (ValueError,TypeError,KeyError,IndexError) as e:
            raise CallFailed('ValueError',str(e)) from e


class CheckedKernel(Kernel):
    def start(self):
        super().start()
        if 'files limited to' not in self.sandbox_note or 'instructions (no network' not in self.sandbox_note:
            self.close()
            raise RuntimeError('The upstream kernel did not initialize its Linux isolation: '+self.sandbox_note)


class Settings(runtime.Settings):
    def api_key(self):
        return 'local-app-server-transport'


def transport(lab,session_dir,logdir,fast):
    path=Path(__file__).resolve().parents[3]/'paired_transport.py'
    spec=importlib.util.spec_from_file_location('paired_hexashell_sol_transport',path)
    upstream=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    class AppServerGateway(upstream.CodexGateway):
        def await_result(self,identifier,deadline,stop):
            result=super().await_result(identifier,deadline,stop)
            if 'thread' in result and 'model' in result:
                record_service(logdir,result['model'],result.get('serviceTier'),fast)
            return result

        def connect(self):
            self.sock,child=socket.socketpair()
            session_dir.mkdir(exist_ok=True,parents=True)
            cmd=[str(lab/'bin/codex'),'app-server','-c','project_doc_max_bytes=0','-c','web_search="disabled"','-c','mcp_servers={}']
            if fast:
                cmd+=['-c','service_tier="fast"']
            for feature in ('apps','shell_tool','memories','image_generation','multi_agent_v2','shell_snapshot'):
                cmd.extend(['--disable',feature])
            try:
                with (logdir/'planner.log').open('ab') as log:
                    self.process=subprocess.Popen(cmd,cwd=session_dir,env=dict(os.environ,CODEX_HOME=str(profile(lab))),
                        stdin=child,stdout=child,stderr=log,close_fds=True)
            finally: child.close()
            self.reader=self.sock.makefile('r',encoding='utf-8')
            def incoming():
                try:
                    for line in self.reader: self.lines.put(json.loads(line))
                finally: self.lines.put(None)
            threading.Thread(target=incoming,daemon=True).start()
        def close(self):
            try: super().close()
            finally:
                proc=getattr(self,'process',None)
                if proc and proc.poll() is None:
                    proc.terminate()
                    try: proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
    return AppServerGateway


def run(native,lab,check=False,fast=False):
    session=TwoArmSession(native)
    settings=Settings(model=MODEL,reasoning_effort='high',skills=False,max_turns=40,budget_s=7200,
                      images_max=20,images_low=14,images_bytes_max=8000000,depth=False)
    if check:
        script=native.folder/'smoke.py'
        script.write_text("s=robot.state(); print(robot.measure('head',128,128)); print(robot.sync({'arm0':{'xyz':s['arm0']['xyz']},'arm1':{'xyz':s['arm1']['xyz']}})['step']); robot.look()\n")
        settings.script=str(script)
    ep=runtime.Episode(session,settings,native.folder/'upstream')
    kernel,gateway=runtime.Kernel,runtime.Gateway
    try:
        runtime.Kernel=CheckedKernel
        if not check:
            runtime.Gateway=functools.partial(transport(lab,native.folder/'model_workspace',native.folder,fast),
                bridge='inherited private socketpair',record=ep.rec.dir,final_messages=lambda: ep.conv.wire() if ep.conv else [])
        ep.run()
    finally:
        runtime.Kernel,runtime.Gateway=kernel,gateway
    record=json.loads((ep.rec.dir/'result.json').read_text())
    if ep.end not in ('finish','episode_over','turn_limit','time_limit','no_tool_call') or not ep.turns:
        raise RuntimeError(f'HexaShell infrastructure termination {ep.end}: {ep.errors}')
    if check and (not native.step or not ep.cells):
        raise RuntimeError('Upstream scripted Cell did not execute a native motion.')
    if record['success']!=native.passed or record['step']!=native.step:
        raise RuntimeError('Upstream and native receipt disagree.')
    return ep.end,ep.turns
