"""Native paired world for a Panda tool host. Only reset verification reads scene state."""
import copy
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
from PIL import Image
import robosuite
from robosuite.controllers import load_composite_controller_config
from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix

DUAL = ('TwoArmLift','TwoArmHandover','TwoArmPegInHole','TwoArmTransport')
SINGLE = ('Lift','Stack','NutAssembly','PickPlace','Door','Wipe','ToolHang')
SIZE = 256

def fingerprint(*arrays):
    h=hashlib.sha256()
    for value in arrays:
        a=np.ascontiguousarray(value)
        h.update(str((a.dtype.str,a.shape)).encode()+a.tobytes())
    return h.hexdigest()


class PandaWorld:
    def __init__(self,task,seed,layout,output=None):
        if robosuite.__version__!='1.5.2' or task not in DUAL+SINGLE:
            raise ValueError('Unsupported native benchmark version or task')
        self.task,self.seed,self.layout=task,seed,Path(layout)
        self.output=Path(output) if output else None
        self.dual=task in DUAL
        self.arms=('left','right') if self.dual else ('arm',)
        self.cameras=({'head':'agentview','left_wrist':'robot0_eye_in_hand','right_wrist':'robot1_eye_in_hand'}
                      if self.dual else {'head':'agentview','wrist':'robot0_eye_in_hand'})
        random.seed(seed)
        np.random.seed(seed)
        config=load_composite_controller_config(robot='Panda')
        if self.dual:
            path=Path(robosuite.__file__).parent/'controllers/config/default/parts/joint_position.json'
            part=json.loads(path.read_text())
            part.update(input_type='absolute',gripper=config['body_parts']['right'].get('gripper',{'type':'GRIP'}))
            config['body_parts']['right']=part
        else:
            config['body_parts']['right'].update(input_type='delta',input_ref_frame='world')
        opts={'env_configuration':'opposed'} if self.dual else {}
        env=robosuite.make(task,robots=['Panda']*len(self.arms),controller_configs=[copy.deepcopy(config) for _ in self.arms],
                seed=seed,use_camera_obs=False,use_object_obs=False,has_renderer=False,has_offscreen_renderer=True,
                render_gpu_device_id=int(os.environ.get('MUJOCO_EGL_DEVICE_ID','0')),hard_reset=False,ignore_done=False,
                horizon=1000,control_freq=20,**opts)
        self.native=env
        try:
            env.reset()
            if output is None:
                self.layout.mkdir(parents=True,exist_ok=True)
                (self.layout/'model.xml').write_text(env.sim.model.get_xml())
                np.save(self.layout/'state.npy',env.sim.get_state().flatten())
            env.reset_from_xml_string((self.layout/'model.xml').read_text())
            env.sim.set_state_from_flattened(np.load(self.layout/'state.npy',allow_pickle=False))
            env.sim.forward()
            self.step,self.over,self.success=0,False,bool(env._check_success())
            if self.success: raise ValueError('The environment reports success at reset.')
            self.opening=dict.fromkeys(self.arms,1.)
            self.robots=dict(zip(self.arms,env.robots))
            self.has_gripper={}
            for a,r in self.robots.items():
                start,end=r.composite_controller._action_split_indexes.get('right_gripper',(0,0))
                self.has_gripper[a]=end>start
            frames=self.images()
            state=env.sim.get_state().flatten()
            params=[mat for cam in self.cameras for mat in self.calibration(cam)]
            initial={'task':task,'seed':seed,'robots':['Panda']*len(self.arms),'arm_joints':{
                a:len(r._ref_joint_pos_indexes) for a,r in self.robots.items()},'has_gripper':self.has_gripper,
                'native_controller':'JOINT_POSITION' if self.dual else 'OSC_POSE',
                'action_dimension':env.action_dim,'frequency':env.control_freq,'horizon':env.horizon,
                'state_sha256':fingerprint(state),'model_sha256':hashlib.sha256((self.layout/'model.xml').read_bytes()).hexdigest(),
                'cameras_sha256':fingerprint(*params)}
            if output is None:
                for cam,rgb in frames.items(): Image.fromarray(rgb).save(self.layout/(cam+'.png'))
                initial['presented_rgb_sha256']=fingerprint(*frames.values())
                (self.layout/'initial.json').write_text(json.dumps(initial,indent=2))
            else:
                reference=json.loads((self.layout/'initial.json').read_text())
                if any(reference[k]!=v for k,v in initial.items()): raise ValueError('Native reset fingerprint mismatch')
                self.golden={cam:np.asarray(Image.open(self.layout/(cam+'.png')).convert('RGB')) for cam in self.cameras}
                for cam,rgb in frames.items():
                    delta=np.abs(rgb.astype(np.int16)-self.golden[cam].astype(np.int16))
                    if delta.max()>2 or np.count_nonzero(delta)>.002*delta.size: raise ValueError('Initial RGB mismatch on '+cam)
                if fingerprint(*self.golden.values())!=reference['presented_rgb_sha256']: raise ValueError('Initial image checksum mismatch')
                self.output.mkdir(parents=True,exist_ok=True)
                (self.output/'initial.json').write_text(json.dumps(reference,indent=2))
            self.initial=reference if output is not None else initial
        except BaseException:
            env.close()
            raise

    def images(self):
        if self.step==0 and hasattr(self,'golden'): return self.golden
        return {cam:np.ascontiguousarray(self.native.sim.render(width=SIZE,height=SIZE,camera_name=name,depth=False)[::-1])
                for cam,name in self.cameras.items()}

    def calibration(self,cam):
        name=self.cameras[cam]
        return get_camera_intrinsic_matrix(self.native.sim,name,SIZE,SIZE),get_camera_extrinsic_matrix(self.native.sim,name)

    def proprio(self):
        d=self.native.sim.data
        return {a:np.array(d.qpos[r._ref_joint_pos_indexes]) for a,r in self.robots.items()},self.opening.copy(),{
            a:float(np.abs(d.qpos[r._ref_gripper_joint_pos_indexes['right']]).sum()) if self.has_gripper[a] else None
            for a,r in self.robots.items()}

    def control(self,targets,openings):
        if self.over: raise ValueError('Episode has ended')
        raw=[]
        pending=self.opening.copy()
        if not set(openings).issubset(self.arms): raise ValueError('Unknown gripper arm')
        if set(targets)!=set(self.arms): raise ValueError('One native target per arm is required')
        for a in self.arms:
            x=np.asarray(targets[a],float)
            if x.shape!=(7 if self.dual else 6,) or not np.isfinite(x).all(): raise ValueError('Malformed native action')
            raw.extend(x)
            if self.has_gripper[a]:
                val=float(openings.get(a,self.opening[a]))
                if not 0<=val<=1: raise ValueError('Opening outside [0,1]')
                raw.append(1.-2.*val)
                pending[a]=val
        action=np.asarray(raw,float)
        if action.size!=self.native.action_dim: raise ValueError('Native action dimension mismatch')
        _,_,done,_=self.native.step(action)
        self.opening.update(pending)
        self.step+=1
        self.success=bool(self.native._check_success())
        self.over=bool(self.success or done or self.step>=self.native.horizon)
        if self.output:
            with (self.output/'native-actions.jsonl').open('a') as f:
                f.write(json.dumps(dict(step=self.step,action=raw,success=self.success,over=self.over))+'\n')
        return self.over

    def close(self): self.native.close()
