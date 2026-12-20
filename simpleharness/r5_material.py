"""Isolated contact material overlay for local L3-02 development episodes."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
from unittest.mock import patch

ASSET = Path(__file__).resolve().parents[1]/'tools/llm4robot/assets/r5_grip_v1.usda'
STUD_ASSET = ASSET.with_name('r5_stud_max.usda')
MATERIAL = '/World/Materials/SimpleHarnessR5GripV1'


def profile(task):
    if task != 'L3-02':
        return 'stock'
    name = os.environ.get('R5_CONTACT_PROFILE', os.environ.get('R5_PAD_PROFILE', 'studmax'))
    if name not in ('grip_v1','stock','studmax'):
        raise ValueError('R5_CONTACT_PROFILE must be studmax, grip_v1 or stock')
    return name


def apply_grip(stage, records, output):
    from pxr import Usd, UsdShade, UsdPhysics
    paths = [record['path'] for record in records]
    if len(set(paths)) != 4 or len(paths)!=4 or any(
            '/link7/collisions/' not in p and '/link8/collisions/' not in p for p in paths):
        raise ValueError('Expected four R5 finger colliders')
    layer = stage.GetSessionLayer()
    info = dict(profile='grip_v1', modified_simulation=True, asset=ASSET.name,
                sha256=sha256(ASSET.read_bytes()).hexdigest(), paths=paths)
    with Usd.EditContext(stage,layer):
        if str(ASSET) not in layer.subLayerPaths:
            layer.subLayerPaths.insert(0, str(ASSET))
        pad = UsdShade.Material.Get(stage,MATERIAL)
        if not pad or not pad.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
            raise RuntimeError('Could not load R5 physics material')
        physics = UsdPhysics.MaterialAPI(pad.GetPrim())
        info.update(static_friction=physics.GetStaticFrictionAttr().Get(),
                    dynamic_friction=physics.GetDynamicFrictionAttr().Get())
        for record in records:
            finger = stage.GetPrimAtPath(record['path'])
            binding = UsdShade.MaterialBindingAPI.Apply(finger)
            binding.Bind(pad,UsdShade.Tokens.strongerThanDescendants,'physics')
            applied,_ = binding.ComputeBoundMaterial('physics')
            if not applied or str(applied.GetPath()) != MATERIAL:
                raise RuntimeError('Finger material not bound on '+record['path'])
            record['pad_profile'] = info['profile']
            record['pad_sha256'] = info['sha256']
    (output/'finger_material.json').write_text(json.dumps(info,indent=2))


def apply_stud(stage, output):
    # Preserve both component coefficients. Change only the stud combine rule.
    from pxr import UsdPhysics
    def read(part):
        prim = stage.GetPrimAtPath('/World/L2/anchor_assembly/'+part+'/Looks/Contact')
        if not prim or not prim.HasAPI(UsdPhysics.MaterialAPI):
            raise ValueError('Missing contact material on '+part)
        api = UsdPhysics.MaterialAPI(prim)
        mode = prim.GetAttribute('physxMaterial:frictionCombineMode')
        return dict(static=api.GetStaticFrictionAttr().Get(),dynamic=api.GetDynamicFrictionAttr().Get(),
                    combine=mode.Get() if mode else 'average')
    before = read('AnchorBody')
    nut = read('Nut')
    if before!=nut or before['combine']!='average':
        raise ValueError('Expected matching original stud and nut friction')
    layer = stage.GetSessionLayer()
    layer.subLayerPaths.insert(0,str(STUD_ASSET))
    after = read('AnchorBody')
    if after!=dict(before,combine='max') or read('Nut')!=nut:
        raise RuntimeError('Unexpected material after loading the stud layer')
    info = dict(profile='studmax',modified_simulation=True,asset=STUD_ASSET.name,
                sha256=sha256(STUD_ASSET.read_bytes()).hexdigest(),robot_profile='stock',
                original=before,actual=after,nut=nut)
    (output/'stud_material.json').write_text(json.dumps(info,indent=2))


@contextmanager
def configured(task, output):
    name = profile(task)
    if name=='stock':
        yield name
        return
    from robot_tasks.backends import tuojing_lab
    original = tuojing_lab.apply_l2_finger_collisions
    def configure(stage,robot):
        records = original(stage,robot)
        if name=='studmax':
            apply_stud(stage,output)
        else:
            apply_grip(stage,records,output)
        return records
    with patch.object(tuojing_lab,'apply_l2_finger_collisions',configure):
        yield name
