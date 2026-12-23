"""Free-space double-arm precision test in a dedicated simulation smoke run."""
import json
import os
import numpy as np

from simpleharness.adapters.llm4robot.r5 import public, dispatch
from simpleharness.adapters.llm4robot.r5_bimanual import plans, reanchor, correct_free_space
from simpleharness.adapters.llm4robot.r5_contact import Reach, matrix, orient, rotation


def encode(value):
    if isinstance(value,np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def check(args, toolkit, backend, workspace, prompt, images, deadline):
    if not args.smoke or args.task!='L3-03' or not os.environ.get('R5_OVERVIEW'):
        raise ValueError('requires an R5 overview fit and a simulated L3-03 smoke run')
    robo=toolkit.robo
    def state():
        return public(robo.state())
    def move(arm,goal):
        t=robo.move_to(goal[0].tolist(),arm,goal[1].tolist())
        record(dict(arm=arm,goal=goal,status=t.status,reached=t.reached,message=t.message))
        return t.reached

    initial=state()
    base=(Reach(initial,'right').base+Reach(initial,'left').base)/2
    sweep=args.output/'sweep'
    sweep.mkdir()
    meta=dispatch(robo,'camera_meta',['overview'])
    np.save(sweep/'intrinsics.npy',meta['intrinsic_matrix'])
    def capture(arm):
        s=state()
        name=str(s['decisions'])
        np.save(sweep/(name+'.npy'),robo.depth('overview'))
        return dict(name=name,tcp=s['tcp'][arm],opening=s['opening'][arm])

    with (args.output/'pair.jsonl').open('x') as log,(sweep/'views.jsonl').open('x') as views:
        def record(row):
            print(json.dumps(row,default=encode),file=log,flush=True)
        def toggle(arm,index):
            before=capture(arm)
            robo.gripper(arm,1. if before['opening']<.5 else 0.)
            after=capture(arm)
            print(json.dumps(dict(arm=arm,index=index,split='check',frames=[before,after])),
                  file=views,flush=True)

        completed=0
        sets={
            'spread':[(-.455,.135,30,0),(-.415,.145,30,15),(-.45,.14,25,25),
                      (-.46,.145,42,48),(-.39,.18,55,30),(-.40,.16,20,15)],
            'flat':[(-.32,.21,25,0),(-.37,.175,15,0),(-.275,.245,35,0)],
            'angled':[(-.39,.17,45,35),(-.36,.16,65,45),(-.345,.18,5,30),
                      (-.37,.17,55,15),(-.34,.20,40,40),(-.32,.19,30,50)]
        }
        for i,(dy,dz,yaw,pitch) in enumerate(sets[os.environ.get('R5_POSES','flat')]):
            center=base+[0.,dy,dz]
            axis=rotation([0,0,1],np.deg2rad(yaw))@rotation([0,1,0],-np.deg2rad(pitch))[:,0]
            cross=np.cross([0,0,1],axis)
            q=orient([0,-.15,-1],cross)
            grip=center-.055*axis
            nut=center+.045*axis
            if os.environ.get('R5_POSES')=='spread':
                center=base+[-.04,dy,dz]
                grip=center-.065*axis
                nut=center+.055*axis
                q=orient([.6,-.7,-.55],[1.,1.,0.])
            start=state()
            options=plans(start,grip,q,nut,axis,cross)
            record(dict(index=i,candidates=len(options),axis=axis,grip=grip,nut=nut))
            if start['decisions']+12>args.max_decisions:
                break
            if not options or not move('right',options[0]['right']):
                continue
            toggle('right',i)
            anchored=None
            for plan in options[:3]:
                targets=reanchor(plan,state()['tcp']['right'])
                if move('left',targets['pre']):
                    anchored=targets
                    break
            if anchored is None:
                continue
            if not move('left',anchored['contact']):
                if not move('left',anchored['pre']):
                    break
                continue
            toggle('left',i)
            for stage in ['contact','turn']:
                if stage=='turn' and not move('left',anchored[stage]):
                    break
                tcp=state()['tcp']
                expected=reanchor(plan,tcp['right'])[stage]
                err=np.asarray(tcp['left']['xyz'])-expected[0]
                dr=matrix(expected[1]).T@matrix(tcp['left']['quat_wxyz'])
                record(dict(index=i,stage=stage,relative_mm=float(np.linalg.norm(err)*1000),
                            relative_deg=float(np.rad2deg(np.arccos(np.clip((np.trace(dr)-1)/2,-1,1)))),
                            tcp=tcp))
                if os.environ.get('R5_CORRECT')=='1':
                    try:
                        correction=correct_free_space(expected,tcp['left'])
                    except ValueError as exc:
                        record(dict(index=i,stage=stage,correction_skip=str(exc)))
                    else:
                        if correction is not None and move('left',correction):
                            actual=state()['tcp']
                            goal=reanchor(plan,actual['right'])[stage]
                            delta=np.asarray(actual['left']['xyz'])-goal[0]
                            rot=matrix(goal[1]).T@matrix(actual['left']['quat_wxyz'])
                            record(dict(index=i,stage=stage+'_corrected',
                                        relative_mm=float(np.linalg.norm(delta)*1000),
                                        relative_deg=float(np.rad2deg(np.arccos(np.clip((np.trace(rot)-1)/2,-1,1)))),
                                        tcp=actual))
                if stage=='turn':
                    completed+=1
            if not move('left',anchored['pre']):
                break
    return dict(status='engineering_check',runtime='r5_pair',completed=completed)
