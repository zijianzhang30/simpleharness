"""Bind the frozen BiForge single Panda Cell API and trajectory controller to robosuite."""
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from robosuite.utils.camera_utils import get_real_depth_map
from simpleharness.adapters.libero import policy
from simpleharness.core.episode import loop
from simpleharness.feedback.progress import estimate_holding,gripper_settled
from simpleharness.manipulation.trajectory import track

class NativePanda:
    """Simulation-only binding. Uses robot proprioception, calibrated images and native delta control."""
    def __init__(self,world):
        self.world,self.env=world,self
        self.frames={}
        self._backend=SimpleNamespace(env_steps=self.recorded_frame_count)
    @property
    def terminated(self): return self.world.over and self.world.step<self.world.native.horizon
    @property
    def truncated(self): return self.world.step>=self.world.native.horizon
    def recorded_frame_count(self): return self.world.step
    def raw_obs(self):
        robot=self.world.robots['arm']
        sim=self.world.native.sim
        site=robot.eef_site_id['right']
        return dict(robot0_eef_pos=np.array(sim.data.site_xpos[site]),robot0_eef_quat=Rotation.from_matrix(sim.data.site_xmat[site].reshape(3,3)).as_quat(),
                    robot0_joint_pos=np.array(sim.data.qpos[robot._ref_joint_pos_indexes]))
    def state(self):
        o=self.raw_obs()
        gap=self.world.proprio()[2]['arm']
        return SimpleNamespace(step=self.world.step,eef_pos=o['robot0_eef_pos'],eef_quat=o['robot0_eef_quat'],
                               joint_pos=o['robot0_joint_pos'],gripper_opening=gap,terminated=self.terminated,truncated=self.truncated)
    def observe(self,name):
        cam={'agentview':'head','wrist':'wrist'}[name]
        if self.world.step not in self.frames:
            self.frames={self.world.step:{}}
        cache=self.frames[self.world.step]
        if cam not in cache:
            rgb,depth=self.world.native.sim.render(width=256,height=256,camera_name=self.world.cameras[cam],depth=True)
            color=self.world.images()[cam] if self.world.step==0 else np.ascontiguousarray(rgb[::-1])
            raw=np.ascontiguousarray(depth[::-1])
            z=get_real_depth_map(self.world.native.sim,raw)
            cache[cam]=(SimpleNamespace(id=(self.world.step,cam),state=self.state(),rgb=color),z)
        return cache[cam][0]
    def pixel_to_3d(self,frame,pixel):
        step,cam=frame
        if step!=self.world.step:raise ValueError('Observe again after motion')
        row,col=pixel
        if not all(type(v) is int and 0<=v<256 for v in pixel):raise ValueError('Expected row,column in [0,255]')
        z=float(self.frames[step][cam][1][row,col])
        if not np.isfinite(z) or z<=0:raise ValueError('No valid depth at this pixel')
        k,T=self.world.calibration(cam)
        return (T[:3,:3]@(z*np.linalg.solve(k,[col,row,1]))+T[:3,3]).tolist()
    def _step_env(self,action):
        a=np.asarray(action,float)
        self.world.control({'arm':a[:6]},{'arm':(1.-a[6])*.5})
    def move(self,pose):
        opened=self.world.opening['arm']>.5
        result,info=track(self,pose[:3],hand_angles=pose[3:] if len(pose)>3 else None,max_steps=min(150,self.world.native.horizon-self.world.step),
                          gripper=-1. if opened else 1.)
        error=float(result['final_dist_m'])
        status=info['status'] or ('reached' if error<=.012 else 'out_of_steps')
        return SimpleNamespace(ok=status=='reached',status=status,error_m=error)
    def gripper(self,cmd):
        if not self.world.has_gripper['arm']:raise ValueError('This native end effector has no actuated fingers.')
        gaps=[]
        for _ in range(min(20,self.world.native.horizon-self.world.step)):
            self._step_env(np.r_[np.zeros(6),cmd])
            gaps.append(self.world.proprio()[2]['arm'])
            if self.world.over or gripper_settled(gaps,require_open=cmd<0):break
        settled=gripper_settled(gaps,require_open=cmd<0)
        return SimpleNamespace(ok=settled and (cmd<0 or estimate_holding(cmd,gaps) is True),status='commanded',error_m=None)

def run(world,instruction,reply,record,spawn):
    native=NativePanda(world)
    toolkit=SimpleNamespace(_globals={'robo':native},robo=native)
    controller=policy.Panda(toolkit,world.native.horizon)
    guide=policy.GUIDE.replace('LIBERO stops', 'robosuite stops')+'\nThis is a fixed Panda in a native robosuite task, in world coordinates. '+(
        'The hand holds a fixed wiping tool and has no actuated fingers.' if not world.has_gripper['arm'] else 'The gripper has measured finger opening.')
    caps=dict(arms=['arm'],depth=True,sync=False,grip_measured=world.has_gripper['arm'],feedback_resolution='native_command')
    return loop(controller,'robosuite',instruction,reply,record,policy.program(),guide,40,7200,caps,'Panda native trajectory control',spawn=spawn)
