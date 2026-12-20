import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import unittest
from tempfile import TemporaryDirectory

import numpy as np

from simpleharness.r5 import dispatch
from simpleharness.r5_contact import forward, matrix, orient, quaternion, rotation
from simpleharness.r5_bimanual import plans, bind_precision, reanchor, correct_free_space
from simpleharness.r5_calibration import align, quality, samples, fitted_meta


def observation():
    rot=rotation([0.,0.,1.],-np.pi/2)
    p,r=forward(np.zeros(6))
    tcp={a:dict(xyz=rot@p+[x,1.56,.89],quat_wxyz=quaternion(rot@r))
         for a,x in [('right',-.066),('left',.404)]}
    return dict(tcp=tcp,joints_rad={k:[0.]*6 for k in tcp})


class PrecisionTest(unittest.TestCase):
    def test_no_extrinsic_fallback(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'camera.json'
            stats=[dict(arm=arm,index=i,opening=x,split='check',surface_p90_mm=.6,within_2mm=.98)
                   for arm in ['right','left'] for i in [0,1] for x in [0.,1.]]
            data=dict(schema='r5-overview-v1',accepted=True,width=1280,height=954,
                      intrinsics=np.diag([950.,950.,1.]).tolist(),
                      camera_to_world=np.eye(4).tolist(),stats=stats)
            path.write_text(json.dumps(data))
            robot=SimpleNamespace(depth=lambda cam: np.zeros((954,1280)))
            # This host has no camera_meta method at all.
            with patch.dict(os.environ,R5_OVERVIEW=str(path)):
                meta=dispatch(robot,'camera_meta',['overview'])
            self.assertTrue(quality(stats))
            np.testing.assert_allclose(np.array(meta['intrinsic_matrix'])[:2,2],[-.5,-.5])
            np.testing.assert_allclose(meta['extrinsic_matrix'],np.diag([1,-1,-1,1]))
            with self.assertRaises(ValueError):
                fitted_meta(path,(960,1280))
            stats[-1]['surface_p90_mm']=1.6
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                fitted_meta(path,(954,1280))

    def test_correction(self):
        pose=dict(xyz=[.1,.2,1.],quat_wxyz=[1.,0.,0.,0.])
        q=quaternion(rotation([0.,1.,0.],np.deg2rad(.3)))
        target=([.102,.2,1.],q)
        p,result=correct_free_space(target,pose)
        np.testing.assert_allclose(p,[.104,.2,1.])
        np.testing.assert_allclose(matrix(result),matrix(q)@matrix(q),atol=1e-9)
        with self.assertRaises(ValueError):
            correct_free_space(([.109,.2,1.],q),pose)
        self.assertIsNone(correct_free_space((pose['xyz'],pose['quat_wxyz']),pose))

    def test_depth_pairs(self):
        tcp=dict(xyz=[0,0,0],quat_wxyz=[1,0,0,0])
        row=dict(arm='left',index=1,split='fit',frames=[dict(opening=a,tcp=tcp) for a in [0,1]])
        a,b=np.ones((2,100,100))
        a[10:20,20:30]=.7
        b[10:20,30:40]=.7
        k=np.diag([100.,100.,1.])
        views=samples(row,[a,b],k)
        np.testing.assert_allclose(views[0].points[0],[.1435,.0735,.7])
        with self.assertRaises(ValueError):
            samples(row,[a,a],k)
        row['frames'][1]['tcp']=dict(tcp,xyz=[0,0,.004])
        with self.assertRaises(ValueError):
            samples(row,[a,b],k)

    def test_rigid_fit(self):
        x=np.random.default_rng(12).normal(size=(20,3))
        r=rotation([2,1,0],1.)
        y=x@r.T+[.12,1.1,.8]
        a,b=align(x,y)
        np.testing.assert_allclose(x@a.T+b,y,atol=1e-9)
        with self.assertRaises(ValueError):
            align(x*0,y)

    def test_joint_plan_and_recovery(self):
        state=observation()
        right=state['tcp']['right']
        grip=[.09,1.18,1.04]
        q=orient([.6,-.7,-.55],[1,1,0])
        axis=np.array([.8660254,.5,0.])
        normal=np.cross([0.,0.,1.],axis)
        nut=grip+.12*axis
        goals=plans(state,grip,q,nut,axis,normal,rise=.002)
        self.assertTrue(goals)
        self.assertEqual(plans(state,grip,q,[4,1,1],axis,normal),[])
        next_plan=goals[0]
        np.testing.assert_allclose(next_plan['turn'][0]-next_plan['contact'][0],.002*axis,atol=1e-9)
        rot=rotation(axis,np.deg2rad(15))
        np.testing.assert_allclose(matrix(next_plan['turn'][1]),rot@matrix(next_plan['contact'][1]),atol=1e-9)
        dr=rotation([0,0,1],.14)
        shifted=dict(xyz=np.add(grip,[.002,0.,0.]),quat_wxyz=quaternion(dr@matrix(q)))
        corrected=reanchor(next_plan,shifted)
        np.testing.assert_allclose(corrected['contact'][0],shifted['xyz']+dr@(.13*axis),atol=1e-8)
        robo=SimpleNamespace(state=lambda:state)
        bind_precision(robo)
        now=matrix(right['quat_wxyz'])@matrix(q).T
        measured=right['xyz']+now@(nut-grip)
        p=robo.present(grip,q,measured,now@axis,now@normal)
        self.assertTrue(p)
        np.testing.assert_allclose(p[0]['pre'][0],next_plan['pre'][0])
