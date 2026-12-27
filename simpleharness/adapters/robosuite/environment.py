"""Native scoring and a shared observable, world-frame two-arm action interface."""
import copy
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import robosuite
from PIL import Image
from robosuite.controllers import load_composite_controller_config
from robosuite.utils import camera_utils
from scipy.spatial.transform import Rotation

TASKS = {
    'TwoArmLift': 'Use the two arms to lift the pot by its handles above the table.',
    'TwoArmHandover': 'Use arm0 to pick up the hammer and hand it to arm1. Finish with arm1 holding its handle above the table and arm0 released.',
    'TwoArmPegInHole': 'Align the peg attached to one arm with the hole in the plate attached to the other arm and insert it.',
    'TwoArmTransport': 'Move the payload from its start bin into the target bin, and move the trash from the target bin into the trash bin.',
}
CAMS = {'head':'agentview', 'arm0':'robot0_eye_in_hand', 'arm1':'robot1_eye_in_hand'}
SIZE = 256
ARMS = ('arm0','arm1')


def vector(x):
    a = np.asarray(x, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError('Expected three finite numbers.')
    return a


def array_digest(arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str((a.dtype.str,a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


class Native:
    def __init__(self, task, seed, logdir, layout=None):
        if robosuite.__version__ != '1.5.2' or task not in TASKS:
            raise ValueError('This protocol uses robosuite 1.5.2 and its four native two-arm tasks.')
        self.task, self.seed, self.folder = task, seed, Path(logdir)
        self.folder.mkdir(parents=True, exist_ok=True)
        random.seed(seed)
        np.random.seed(seed)
        config = load_composite_controller_config(robot='Panda')
        config['body_parts']['right'].update(input_type='absolute', input_ref_frame='world')
        self.env = robosuite.make(task, robots=['Panda','Panda'], env_configuration='opposed',
            controller_configs=[copy.deepcopy(config),copy.deepcopy(config)], seed=seed,
            has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False,
            use_object_obs=False, render_gpu_device_id=int(os.environ.get('MUJOCO_EGL_DEVICE_ID','0')),
            hard_reset=False, ignore_done=False, horizon=1000, control_freq=20)
        self.env.reset()
        frozen_layout=layout or self.folder
        if layout is None:
            (frozen_layout/'model.xml').write_text(self.env.sim.model.get_xml())
            np.save(frozen_layout/'state.npy',self.env.sim.get_state().flatten())
        # Use the serialized model for the reference render as well as both policy renders.
        self.env.reset_from_xml_string((frozen_layout/'model.xml').read_text())
        self.env.sim.set_state_from_flattened(np.load(frozen_layout/'state.npy',allow_pickle=False))
        self.env.sim.forward()
        self.step, self.passed, self.over = 0, bool(self.env._check_success()), False
        if self.passed:
            raise RuntimeError('Already successful at reset')
        self.grip = [-1., -1.]
        self.sites = [r.eef_site_id['right'] for r in self.env.robots]
        self.has_grip = ['right_gripper' in r.composite_controller._action_split_indexes for r in self.env.robots]
        self.frames, self.last_frame = {}, -1
        sim = self.env.sim
        model_arrays = [getattr(sim.model,n) for n in ('body_pos','body_quat','geom_pos','geom_quat','geom_size','geom_rgba','mesh_vert','cam_pos','cam_quat','cam_fovy')]
        self.capture()
        render_sha=array_digest([self.frames[c][0] for c in CAMS])
        diffs={}
        if layout is not None:
            for cam,(rgb,depth) in self.frames.items():
                reference=np.asarray(Image.open(layout/('start-'+cam+'.png')).convert('RGB'))
                delta=np.abs(rgb.astype(np.int16)-reference.astype(np.int16))
                diffs[cam]=dict(max_level=int(delta.max()),changed_channels=int(np.count_nonzero(delta)))
                if delta.max()>2 or np.count_nonzero(delta)>.002*delta.size:
                    raise RuntimeError(f'Start render differs materially on {cam}: {diffs[cam]}')
                self.frames[cam]=(reference,depth)
        self.reset = dict(task=task,seed=seed,version=robosuite.__version__, robots=['Panda','Panda'],
            configuration='opposed', initial_sha256=array_digest([sim.data.qpos,sim.data.qvel,*model_arrays]),
            images_sha256=array_digest(self.capture()), cameras=list(CAMS), has_gripper=self.has_grip,
            horizon=self.env.horizon, frequency=self.env.control_freq, action_dimension=self.env.action_dim,
            raw_render_sha256=render_sha,render_differences=diffs,
            camera_sha256=array_digest([a for cam in CAMS for a in self.calibration(cam)]))
        for cam in CAMS:
            Image.fromarray(self.frames[cam][0]).save(self.folder/('start-'+cam+'.png'))
        self.reset['depth_sha256']=array_digest([self.frames[c][1] for c in CAMS])
        if layout is not None:
            reference=json.loads((layout/'reset.json').read_text())
            for key in ('initial_sha256','camera_sha256','depth_sha256','images_sha256'):
                if self.reset[key]!=reference[key]: raise RuntimeError('Layout mismatch: '+key)
        (self.folder/'reset.json').write_text(json.dumps(self.reset,indent=2))

    @property
    def source(self):
        return self

    def poses(self):
        d = self.env.sim.data
        return [(np.array(d.site_xpos[i]), Rotation.from_matrix(d.site_xmat[i].reshape(3,3))) for i in self.sites]

    def state(self):
        result = dict(step=self.step, remaining=self.env.horizon-self.step)
        for i,(p,r) in enumerate(self.poses()):
            robot = self.env.robots[i]
            state = dict(xyz=p.tolist(), rotvec=r.as_rotvec().tolist(), rotation_matrix=r.as_matrix().tolist(),
                         has_gripper=self.has_grip[i])
            if self.has_grip[i]:
                adr = robot._ref_gripper_joint_pos_indexes['right']
                state['finger_joint_positions_m'] = np.asarray(self.env.sim.data.qpos[adr]).tolist()
                state['gripper_command'] = 'close' if self.grip[i]>0 else 'open'
            result[ARMS[i]]=state
        return result

    def capture(self):
        if self.last_frame != self.step:
            for cam, native in CAMS.items():
                if self.step==0:
                    rgb,depth=self.env.sim.render(width=SIZE,height=SIZE,camera_name=native,depth=True)
                else:
                    rgb=self.env.sim.render(width=SIZE,height=SIZE,camera_name=native,depth=False)
                    depth=None
                self.frames[cam]=(np.ascontiguousarray(rgb[::-1]),depth)
            self.last_frame=self.step
        return [self.frames[c][0] for c in CAMS]

    def calibration(self,cam):
        return (camera_utils.get_camera_intrinsic_matrix(self.env.sim,CAMS[cam],SIZE,SIZE),
                camera_utils.get_camera_extrinsic_matrix(self.env.sim,CAMS[cam]))

    def ray(self, cam, row, col):
        if cam not in CAMS or type(row) is not int or type(col) is not int or not(0<=row<SIZE and 0<=col<SIZE):
            raise ValueError('Expected camera and integer (row,col) in 0..255.')
        K,T=self.calibration(cam)
        v=T[:3,:3] @ np.linalg.solve(K,[col,row,1.])
        return T[:3,3],v/np.linalg.norm(v)

    def measure(self,cam,row,col,z=None,pair=None):
        p,v=self.ray(cam,row,col)
        if z is not None and pair is not None: raise ValueError('Choose z or pair.')
        if z is not None:
            if abs(v[2])<1e-6: raise ValueError('Ray parallel to plane.')
            t=(float(z)-p[2])/v[2]
            if not np.isfinite(t) or t<=0: raise ValueError('Plane behind camera.')
            return (p+t*v).tolist()
        if pair is None: return {'origin':p.tolist(),'unit_direction':v.tolist()}
        cam2,r2,c2=pair
        if cam2==cam: raise ValueError('Use a different camera.')
        q,w=self.ray(cam2,r2,c2)
        if np.linalg.norm(np.cross(v,w))<.05: raise ValueError('Insufficient stereo baseline.')
        t,u=np.linalg.lstsq(np.column_stack([v,-w]),q-p,rcond=None)[0]
        a,b=p+t*v,q+u*w
        if min(t,u)<=0 or np.linalg.norm(a-b)>.03: raise ValueError('Pixels do not form a reliable match.')
        return ((a+b)/2).tolist()

    def motion(self, targets, grips, wait=None):
        if self.over:
            raise ValueError('Episode ended')
        if not isinstance(targets,dict) or not isinstance(grips,dict) or (targets.keys()|grips.keys())-set(ARMS):
            raise ValueError('Expected arm0 or arm1.')
        start=self.poses()
        final=list(start)
        commands=list(self.grip)
        duration=1
        for arm,spec in targets.items():
            i=ARMS.index(arm)
            if not isinstance(spec,dict) or not spec or spec.keys()-{'xyz','rotvec'}:
                raise ValueError('Pose uses xyz and/or rotvec.')
            p0,r0=start[i]
            xyz=vector(spec.get('xyz',p0))
            r=Rotation.from_rotvec(vector(spec['rotvec'])) if 'rotvec' in spec else r0
            if np.linalg.norm(xyz-p0)>1.5:
                raise ValueError('Target more than 1.5 m from hand.')
            final[i]=(xyz,r)
            duration=max(duration,int(np.ceil(max(np.linalg.norm(xyz-p0)/.014,(r*r0.inv()).magnitude()/.09))))
        for arm,cmd in grips.items():
            i=ARMS.index(arm)
            if not self.has_grip[i] or cmd not in ('open','close'):
                raise ValueError('Gripper unavailable or expected open/close.')
            commands[i]=1. if cmd=='close' else -1.
        self.grip=commands
        if wait is not None and (type(wait) is not int or not 1<=wait<=60):
            raise ValueError('wait accepts 1..60 native steps.')
        count=wait if wait is not None else duration+(8 if grips else 3)
        before=self.step
        for j in range(min(count,self.env.horizon-self.step)):
            fraction=min((j+1)/duration,1.)
            parts=[]
            for i,((p0,r0),(p1,r1)) in enumerate(zip(start,final)):
                r=Rotation.from_rotvec(fraction*(r1*r0.inv()).as_rotvec())*r0
                parts.extend([*(p0+fraction*(p1-p0)),*r.as_rotvec()])
                if self.has_grip[i]:
                    parts.append(self.grip[i])
            _,_,done,_=self.env.step(np.asarray(parts))
            self.step+=1
            self.passed=bool(self.env._check_success())
            self.over=self.passed or bool(done) or self.step>=self.env.horizon
            if self.over: break
        current=self.poses()
        errors={arm:dict(position_m=float(np.linalg.norm(current[i][0]-final[i][0])),
                         orientation_rad=float((current[i][1]*final[i][1].inv()).magnitude()))
                for i,arm in enumerate(ARMS) if arm in targets}
        answer=dict(steps_used=self.step-before,step=self.step,errors=errors,
                    ok=all(x['position_m']<.018 and x['orientation_rad']<.16 for x in errors.values()),state=self.state())
        with (self.folder/'actions.jsonl').open('a') as f:
            print(json.dumps(dict(start=before,end=self.step,targets=targets,grips=grips,wait=wait,
                                  errors=errors,terminal=self.over,success=self.passed)),file=f)
        return answer

    def dispatch(self,op,args):
        if op=='look' and not args:
            self.capture()
            return {'step':self.step,'views':list(CAMS)}
        if op=='state' and not args: return self.state()
        if op=='measure': return self.measure(*args)
        if op=='camera':
            K,T=self.calibration(*args)
            return {'K':K.tolist(),'camera_to_world':T.tolist(),'size':SIZE,'pixels':'row,col'}
        if op=='project':
            cam,xyz=args
            K,T=self.calibration(cam)
            v=K@(np.linalg.inv(T)@np.r_[vector(xyz),1.])[:3]
            if v[2]<=0: raise ValueError('Point behind camera.')
            return [float(v[1]/v[2]),float(v[0]/v[2])]
        if op=='move':
            arm,xyz,rot=args
            spec={'xyz':xyz} if xyz is not None else {}
            if rot is not None: spec['rotvec']=rot
            return self.motion({arm:spec},{})
        if op=='sync': return self.motion(*args)
        if op=='gripper':
            arm,cmd=args
            return self.motion({},{arm:cmd})
        if op=='wait': return self.motion({},{},wait=args[0])
        raise ValueError('Unknown operation '+str(op))

    def close(self):
        self.env.close()
