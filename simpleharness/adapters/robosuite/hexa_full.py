"""Native robosuite simulator bindings for the preserved upstream single- and dual-arm tool hosts."""
from functools import partial
import json
from pathlib import Path
import numpy as np
import mujoco
from hexashell.benches import arm as single_arm
from hexashell.benches.libero.host import LiberoHost,check_cam
from hexashell.benches.libero.sim import LiberoSim
from hexashell.benches.libero.server import Server
from hexashell.benches.robotwin.host import TwinHost,Shot
from hexashell.benches.robotwin.scene import TwinScene
from hexashell.benches.session import SimRefused
from hexashell.errors import Refused
from hexashell.kernel.host import CallFailed
from hexashell.motion import driver as dual_driver
from hexashell.motion.driver import EpisodeOver
from hexashell.motion.ik import speed_named
from hexashell.robot.host import RobotHost
from hexashell.runtime import episode as runtime
from hexashell.runtime.session import Session
from hexashell.state import ArmReading,Snapshot
from hexashell.vision.cameras import Camera
from hexashell.vision.rgbd import DepthScene
from .hexa import CheckedKernel,Settings,transport
from .panda_chains import panda_rig

class BoundSingleSim(LiberoSim):
    def __init__(self,w,instruction):
        self.world=w
        sim=w.native.sim
        self.model,self.data=sim.model._model,sim.data._data
        self.horizon,self.size,self.drawn=w.native.horizon,256,False
        self.to_start=np.linalg.inv(self.body_world('robot0_base'))
        self.link0_id=self.model.body('robot0_link0').id
        self.shoulder_id=self.model.body('robot0_link2').id
        self.site_id=w.robots['arm'].eef_site_id['right']
        self.finger_qpos=w.robots['arm']._ref_gripper_joint_pos_indexes['right']
        self.finger_dof=w.robots['arm']._ref_gripper_joint_vel_indexes['right']
        self.cam_ids={'agentview':self.model.camera('agentview').id,'wrist':self.model.camera('robot0_eye_in_hand').id}
        self.robot_geoms=np.array([i for i in range(self.model.ngeom) if
            (self.model.body(int(self.model.geom_bodyid[i])).name or '').startswith(('gripper0_','robot0_','mount0_'))])
        self.arm_qpos,self.arm_dof,self.arm_limits=single_arm.arm_joints(self.model)
        self.facts={'task':w.task,'instruction':instruction,'horizon':self.horizon,'seed':w.seed}
    @property
    def rs(self):return self.world.native
    @property
    def steps(self):return self.world.step
    @property
    def success(self):return self.world.success
    @property
    def over(self):return self.world.over
    def step(self,action):
        if self.over:return False
        v=np.asarray(action,float).copy()
        # Upstream Arm emits commands for OSC in its link0 frame; the new actuator accepts world deltas.
        rotation=self.data.xmat[self.link0_id].reshape(3,3)
        v[:3]=rotation@v[:3]
        v[3:6]=rotation@v[3:6]
        self.world.control({'arm':v[:6]},{'arm':(1.-v[6])*.5})
        return not self.over
    def finger_width(self):
        return super().finger_width() if self.world.has_gripper['arm'] else 0.
    def finger_speed(self):
        return super().finger_speed() if self.world.has_gripper['arm'] else 0.
    def observe(self,cams=None,robot_mask=True):
        data=super().observe(cams,robot_mask)
        if not self.steps:
            golden=self.world.images()
            data['images']={k:golden['head' if k=='agentview' else 'wrist'] for k in data['images']}
        return data

class BoundSingleArm(single_arm.Arm):
    def level(self):
        return super().level() if self.sim.world.has_gripper['arm'] else -1.
    def action(self,arm6,grip,**extra):return np.r_[arm6,grip]

class BoundTwinHost(TwinHost):
    def __init__(self,session,scene,rec,attach):
        self.session,self.depth,self.facts,self.seq=session,False,{'task':session.world.task},0
        self._views=(None,{})
        self.rig,self.chains=panda_rig(session.world)
        self.table_z,self.table_measured,self.table_by=self.rig.table_z,False,'public arena spec'
        first=self.snapshot()
        original=dual_driver.arm_chain
        try:
            dual_driver.arm_chain=lambda arm,rig:self.chains[arm] if rig is self.rig else original(arm,rig)
            RobotHost.__init__(self,None,first,scene=scene,log=rec.event,attach=attach,speed=speed_named('v2'),rig=self.rig)
        finally:dual_driver.arm_chain=original
        scene._chains.update(self.chains)
        self.start_grippers={a:first.arms[a].gripper for a in self.chains}
        m=session.world.native.sim.model._model
        labels=[]
        for i in range(m.ngeom):
            name=m.body(int(m.geom_bodyid[i])).name or ''
            if name.startswith('gripper0_'):v=3
            elif name.startswith('gripper1_'):v=4
            elif name.startswith('robot0_'):v=1
            elif name.startswith('robot1_'):v=2
            elif name.startswith(('mount0_','mount1_')):v=5
            else:v=0
            labels.append(v)
        self.geom_parts=np.asarray(labels,dtype=np.uint8)
    def snapshot(self):
        w=self.session.world
        joints,commands,gaps=w.proprio()
        arms={a:ArmReading(joints=joints[a],flange=c.flange(joints[a]),
                            gripper=np.clip(gaps[a]/.08,0,1) if gaps[a] is not None else 1.) for a,c in self.chains.items()}
        return Snapshot(seq=self.seq,arms=arms,images={},instruction=self.session.instruction,step=w.step,step_limit=w.native.horizon)
    def act(self,action):
        w=self.session.world
        if w.over:raise EpisodeOver(self.session.verdict)
        q={a:np.asarray(action[a+'_arm_joint_state'],float) for a in w.arms}
        grips={a:float(action[a+'_ee_joint_state'][0]) for a in w.arms}
        w.control(q,grips)
        self.seq+=1
        self.snap=self.snapshot()
        if w.over:raise EpisodeOver(self.session.verdict)
        return self.snap
    def views(self,cams=None):
        w=self.session.world
        if self._views[0]!=w.step:self._views=(w.step,{})
        cached=self._views[1]
        names=list(cams or w.cameras)
        missing=[n for n in names if n not in cached]
        if missing:
            frames=w.images()
            for name in missing:
                rgb=frames[name]
                seg=w.native.sim.render(width=256,height=256,camera_name=w.cameras[name],segmentation=True)[::-1]
                mask=(seg[:,:,0]==int(mujoco.mjtObj.mjOBJ_GEOM))&(seg[:,:,1]>=0)&(seg[:,:,1]<len(self.geom_parts))
                ids=np.zeros(mask.shape,dtype=np.uint8);ids[mask]=self.geom_parts[seg[:,:,1][mask]]
                cam=Camera.from_cv(name,*w.calibration(name),rgb.shape[1],rgb.shape[0])
                cached[name]=Shot(name,rgb,cam,ids,w.step)
        return {name:cached[name] for name in names}

class NativeToolSession(Session):
    bench='robosuite'
    deadline_budgets=1
    def __init__(self,w,instruction,url):
        super().__init__({'task_name':w.task,'eval_seed':w.seed})
        self.world,self.text,self.url=w,instruction,url
        self.proxy='hexashell.benches.'+('robotwin' if w.dual else 'libero')+'.proxy'
        self.error=None
    def prompt_folder(self):return 'robosuite-dual' if self.world.dual else 'robosuite-single'
    def prompt_variant(self):return 'rgb' if self.world.dual else None
    @property
    def instruction(self):return self.text
    @property
    def step(self):return self.world.step
    @property
    def step_limit(self):return self.world.native.horizon
    @property
    def over(self):return self.world.over or self.error is not None
    @property
    def verdict(self):return dict(success=self.world.success,step=self.step,step_limit=self.step_limit)
    def fail(self,message):self.error=message
    def over_reason(self):return self.error or 'Native robosuite episode ended.'
    def over_text(self):return self.over_reason()
    def call(self,op,**kwargs):
        try:return self.server.handle(op,kwargs)
        except Refused as e:raise SimRefused(str(e)) from e
    def open(self,settings,rec,attach):
        if not self.url:raise RuntimeError('Missing requested native segmentation service.')
        if self.world.dual:
            self.scene=TwinScene(self.url,log=rec.event)
            self.host=BoundTwinHost(self,self.scene,rec,attach)
        else:
            sim=BoundSingleSim(self.world,self.text)
            self.server=Server()
            self.server.sim=sim
            robot=self.world.robots['arm']
            self.server.robot=BoundSingleArm(sim,robot.composite_controller.part_controllers['right'],robot.gripper['right'])
            self.server.start_tcp,self.server.home_joints=sim.tcp(),sim.arm_joints()
            self.scene=DepthScene(self.url,cams=['agentview','wrist'],check_cam=check_cam,log=rec.event)
            opened=dict(facts=sim.facts,start=sim.proprio(),level=self.server.robot.level())
            self.host=LiberoHost(self,opened,scene=self.scene,log=rec.event,attach=attach)
        self.perception=True
        self.first=self.frames()
        if self.world.dual:self.host.shown=dict.fromkeys(self.first,self.host.snap)
    def dispatch(self,name,args,kwargs):
        if name in ('grip','open','close','grasp') and not any(self.world.has_gripper.values()):
            raise CallFailed('ValueError','The native tool is fixed to the wrist and has no finger actuator.')
        return self.host.dispatch(name,args,kwargs)
    def frames(self):
        return {cam:view.image for cam,view in self.host.views().items()}
    def start_pictures(self):return list(self.first.items())
    def pictures_shown(self):
        if self.world.dual and hasattr(self.host,'pictures_shown'):self.host.pictures_shown()
    def card(self,settings):
        eyes='head, left_wrist, right_wrist' if self.world.dual else 'agentview, wrist'
        return (f'{self.text}\nNative robosuite task {self.world.task}. Cameras: {eyes}. '
                f'Panda fingers available: {self.world.has_gripper}. Native budget: 1000 at 20 Hz.',{'skills':False})
    def conclude(self,timeout_s):return self.verdict
    def close(self):
        if hasattr(self,'scene'):self.scene.close()

def run(world,instruction,check,sam3,lab):
    session=NativeToolSession(world,instruction,sam3)
    settings=Settings(model='gpt-6-astra',reasoning_effort='high',skills=False,max_turns=40,budget_s=7200,
        images_max=20,images_low=14,images_bytes_max=8000000,depth=not world.dual,sam3_url=sam3)
    out=world.output
    if check:
        f=out/'smoke.py'
        if world.dual:
            f.write_text("print(robot.state()); print(robot.to_world('head',(128,128),z=.8)); print(robot.goto('left',by=[0,0,.03])); robot.look('head')\n")
        else:
            f.write_text("print(robot.state()); print(robot.to_world('agentview',(128,128))); print(robot.goto(by=[0,0,.03])); robot.look('agentview')\n")
        settings.script=str(f)
    episode=runtime.Episode(session,settings,out/'upstream')
    kernel,gateway=runtime.Kernel,runtime.Gateway
    try:
        runtime.Kernel=CheckedKernel
        if not check:
            runtime.Gateway=partial(transport(lab,out/'model-workspace',out,True),bridge='local verified Codex app-server',
                record=episode.rec.dir,final_messages=lambda:episode.conv.wire() if episode.conv else [])
        episode.run()
    finally:
        runtime.Kernel,runtime.Gateway=kernel,gateway
    if session.error or episode.end not in ('finish','episode_over','turn_limit','time_limit','no_tool_call') or not episode.turns:
        raise RuntimeError(f'HexaShell upstream termination {episode.end}: {session.error or episode.errors}')
    if check and (world.step<1 or not episode.cells):raise RuntimeError('HexaShell native tool actuator preflight did not move')
    if not check:
        p=out/'model-service.json';m=json.loads(p.read_text());m['effort']='high';p.write_text(json.dumps(m))
    return dict(reason=episode.end,turns=episode.turns)
