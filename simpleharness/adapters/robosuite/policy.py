"""SimpleHarness shared Cell loop on the robosuite two-arm observation boundary."""
import io
import json
import os
import runpy
import sys
from pathlib import Path
from threading import Event

from PIL import Image
from simpleharness.core.codex_stream import CodexPlanner
from simpleharness.core.episode import loop
from simpleharness.core.worker import cell_source
from .environment import CAMS, TASKS

PACKAGE=Path(__file__).resolve().parent
MODEL='gpt-6-astra'
GUIDE="""Two opposed Panda arms, arm0 and arm1. Three 256x256 RGB views in order head, arm0 wrist, arm1 wrist. World metres, +z up. Pixel coordinates are (row,col) from top-left. No saved skills or depth readings. The API returns ordinary dicts/lists.
R.state() reports both hand centres, world rotation vectors (axis times angle in radians), orientation matrices, available grippers and budget. R.camera(name) gives the calibrated intrinsics and camera-to-world transform. R.project(camera,xyz) gives row,col. R.measure(camera,row,col) gives the camera ray; pass z=<estimated world height> to intersect a horizontal plane, or pair=(other_camera,row,col) matching the same feature to triangulate XYZ. R.move('arm0',xyz=None,rotvec=None) sets an absolute position and/or absolute orientation, retaining omitted values. To rotate relatively, compose rotations; a rotation vector is not Euler angles. R.gripper('arm1','open' or 'close') controls an available gripper. R.sync({'arm0':{'xyz':[x,y,z],'rotvec':[rx,ry,rz]}, 'arm1':{'xyz':[...] }},grips={'arm0':'close'}) interpolates both arms together. Omit unchanged fields or hands. R.wait(n) holds both poses for 1..60 steps. R.look() requests all current views. A motion's ok is based on measured hand error, not object contact. Use only public observations and native actions."""


def profile(lab):
    configured = os.environ.get('SIMPLEHARNESS_PROFILE_GUARD')
    if configured:
        guard = Path(configured).resolve(strict=True)
    else:
        choices = list(lab.glob('simpleharness-sol62-6dof-validation38-*/guard.py'))
        if len(choices) != 1:
            raise RuntimeError('Set SIMPLEHARNESS_PROFILE_GUARD to the intended profile guard')
        guard, = choices
    return runpy.run_path(str(guard))['checked_profile']()


def worker_program():
    # The existing worker owns JSON framing and the persistent Cell namespace.
    from simpleharness._paths import ROOT
    body=(ROOT/'simpleharness/adapters/robotwin/worker.py').read_text()
    send=body[body.index('def encode('):body.index('class Frame:')]
    main=body[body.index('for line in sys.stdin:'):]
    imports='import base64, contextlib, io, json, math, sys, traceback\nimport numpy as np\n'
    return imports+send+(PACKAGE/'proxy.py').read_text()+"\nrobo=Robot(lambda op,args,kwargs: call(op,*args))\nenv=dict(robo=robo,math=math,np=np)\n"+main


def png(array):
    stream=io.BytesIO()
    Image.fromarray(array).save(stream,format='PNG')
    return stream.getvalue()


def record_service(folder,model,tier,fast):
    if fast and tier!='priority':
        raise RuntimeError('Model gateway did not confirm priority.')
    (folder/'model-service.json').write_text(json.dumps(dict(model=model,service_tier=tier)))


def run(native,lab,spawn,check=False,fast=False):
    from time import perf_counter
    prompt='Use the provided robo interface. Reply with one executable Python Cell, or FINISH on a separate reply. All camera frames follow the stated order.'
    planner=None
    if not check:
        planner=CodexPlanner(prompt,native.folder/'workspace',MODEL,dict(os.environ,CODEX_HOME=str(profile(lab))),
                             binary=str(lab/'bin/codex'),effort='high',fast=fast)
    def reply(packet,frames,deadline):
        if check:
            return ("s=robo.state(); print(robo.measure('head',128,128)); print(robo.sync({'arm0':{'xyz':s['arm0']['xyz']},'arm1':{'xyz':s['arm1']['xyz']}})['step'])"
                    if packet['turn']==1 else 'FINISH')
        text=''.join(planner((json.dumps(packet),[png(x) for x in frames]),Event(),deadline)).strip()
        record_service(native.folder,planner.model,planner.service_tier,fast)
        if text.startswith('```') and text.endswith('```'):
            text=text.partition('\n')[2][:-3].strip()
        with (native.folder/'replies.jsonl').open('a') as f:
            print(json.dumps(dict(turn=packet['turn'],code=text)),file=f)
        if not text: raise RuntimeError('Empty model reply')
        return cell_source(text)
    def record(row):
        with (native.folder/'cells.jsonl').open('a') as f: print(json.dumps(row),file=f)
    try:
        result=loop(native,'robosuite',TASKS[native.task],reply,record,worker_program(),
                    GUIDE.replace('R.','robo.'),40,7200,dict(arms=['arm0','arm1'],depth=False,sync=True,
                    cameras=list(CAMS),look=True,task_skill=False),'native-OSC_POSE',spawn=spawn)
        if check and (native.step==0 or result['turns']!=2):
            raise RuntimeError('SimpleHarness Cell smoke did not actuate through native simulator.')
        return result['reason'], result['turns']
    finally:
        if planner: planner.close()
