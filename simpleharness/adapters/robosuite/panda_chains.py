"""Panda embodiment bindings for the BiForge and HexaShell joint-space motion planners."""
import numpy as np
import mujoco
from hexashell.benches.arm import PANDA_SITE_TO_TOOL
from hexashell.motion.rig import Rig,GripperModel

# Both existing planners express the approach direction along hand +x.
# On the Panda grip site the gripper model rotates the finger joints relative to the site.
# Use the upstream calibrated Panda transform and verify it against measured finger-joint axes.
TOOL_AXES=PANDA_SITE_TO_TOOL

def pose(p,r):
    x=np.eye(4)
    x[:3,3]=p
    x[:3,:3]=r
    return x


class PandaChain:
    def __init__(self,world,arm,rig):
        self.name,self.rig=arm,rig
        sim=world.native.sim
        r=world.robots[arm]
        self.model=sim.model._model
        self.data=mujoco.MjData(self.model)
        self.data.qpos[:]=sim.data.qpos
        self.qadr=np.asarray(r._ref_joint_pos_indexes,dtype=int)
        self.dof=np.asarray(r._ref_joint_vel_indexes,dtype=int)
        joint_ids=[sim.model.joint_name2id(name) for name in r.robot_model.joints]
        if len(joint_ids)!=7 or len(self.qadr)!=7: raise ValueError('Expected seven Panda joints')
        self.body=self.model.jnt_bodyid[joint_ids]
        self.low,self.high=self.model.jnt_range[joint_ids].T.copy()
        self.site=r.eef_site_id['right']
        root=sim.model.body_name2id(r.robot_model.root_body)
        self.base=pose(sim.data.body_xpos[root],sim.data.body_xmat[root].reshape(3,3))
        self.last=None
        if world.has_gripper[arm]:
            finger_names=r.gripper['right'].joints
            axes=np.asarray([sim.data._data.xaxis[sim.model.joint_name2id(n)] for n in finger_names])
            actual_y=sim.data.site_xmat[self.site].reshape(3,3)@TOOL_AXES[:,1]
            if len(axes)!=2 or np.min(np.abs(axes@actual_y))<.995:
                raise RuntimeError('Panda tool closing axis disagrees with the measured joint axes')

    def _forward(self,q):
        q=np.asarray(q,float)
        if q.shape!=(7,) or not np.isfinite(q).all(): raise ValueError('Invalid Panda joint positions')
        if self.last is None or not np.array_equal(q,self.last):
            self.data.qpos[self.qadr]=q
            mujoco.mj_kinematics(self.model,self.data)
            mujoco.mj_comPos(self.model,self.data)
            self.last=q.copy()
        return self.data

    def grasp_pose(self,q,reach=None):
        data=self._forward(q)
        r=data.site_xmat[self.site].reshape(3,3)@TOOL_AXES
        offset=(self.rig.grasp_reach if reach is None else reach)-self.rig.grasp_reach
        return pose(data.site_xpos[self.site]+offset*r[:,0],r)

    def flange(self,q):return self.grasp_pose(q,0)
    def frames(self,q):
        d=self._forward(q)
        return [pose(d.xpos[b],d.xmat[b].reshape(3,3)) for b in self.body]+[self.flange(q)]

    def jacobian(self,q,reach=None):
        tcp=self.grasp_pose(q,reach)
        dp=np.zeros((3,self.model.nv))
        dr=np.zeros_like(dp)
        mujoco.mj_jac(self.model,self.data,dp,dr,tcp[:3,3].copy(),int(self.model.site_bodyid[self.site]))
        return np.vstack((dp[:,self.dof],dr[:,self.dof])),tcp

    def clip(self,q):return np.clip(np.asarray(q,float),self.low,self.high)
    def within_range(self,q,slack=1e-6):
        q=np.asarray(q)
        return bool(q.shape==(7,) and np.all(q>=self.low-slack) and np.all(q<=self.high+slack))


def panda_rig(world):
    env=world.native
    dims=np.asarray(getattr(env,'table_full_size',[.8,.8,.05]),float)
    centers=np.asarray(getattr(env,'table_offsets',getattr(env,'table_offset',[0,0,.8])),float).reshape(-1,3)
    z=float(centers[0,2])
    pad=world.has_gripper['left']
    reach=.097 if pad else 0.
    ranges=env.sim.model.jnt_range[[env.sim.model.joint_name2id(x) for x in world.robots['left'].robot_model.joints]]
    bases={}
    for name,robot in world.robots.items():
        b=env.sim.model.body_name2id(robot.robot_model.root_body)
        m=env.sim.data.body_xmat[b].reshape(3,3)
        bases[name]=(tuple(env.sim.data.body_xpos[b]),float(np.arctan2(m[1,0],m[0,0])))
    rig=Rig(name='Panda-opposed',bases=bases,urdf=None,tips={},joint_ranges=tuple(map(tuple,ranges)),grasp_reach=reach,
            tip_reach=reach+(.012 if pad else 0.),table_z=z,table_x=(float(centers[:,0].min()-dims[0]/2),float(centers[:,0].max()+dims[0]/2)),
            table_y=(float(centers[:,1].min()-dims[1]/2),float(centers[:,1].max()+dims[1]/2)),
            gripper=GripperModel(gap=lambda reading,squeezing:float(reading)*.08,closed=.025,jammed=.98,leads=False,open_gap_m=.08),step_s=.05)
    return rig,{arm:PandaChain(world,arm,rig) for arm in world.arms}
