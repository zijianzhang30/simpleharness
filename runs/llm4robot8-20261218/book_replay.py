"""Offline reconstruction using the public overview calibration and recorded depth."""
from pathlib import Path
import sys,json
import numpy as np

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from simpleharness.r5_contact import rectangle,matrix
from simpleharness.r5_layers import visible_layers


def find(node,key):
    if not isinstance(node,dict):
        return
    if key in node:
        return node[key]
    for v in node.values():
        match=find(v,key)
        if match:
            return match


def frames(d):
    cam=find(json.loads((d/'scene.json').read_text()),'camera_mount_overrides')['overview']
    fx,fy,cx,cy=cam['intrinsics']
    pos=cam['pose'][:3]
    orient=matrix(cam['pose'][3:])
    for f in sorted((d/'depth/overview').glob('*.npy')):
        dep=np.load(f)
        if int(f.stem)==0:
            y,x=np.indices(dep.shape)
            rays=np.stack([(x-cx)/fx,-(y-cy)/fy,-np.ones_like(y)],-1)@orient.T
        xyz=rays*dep[...,None]+pos
        yield int(f.stem),xyz


def replay(d):
    # Development thresholds selected after inspecting the two SimpleHarness runs.
    # Never inspect state, contact forces, per-object geometry or native scoring here.
    rows=[]
    for n,xyz in frames(d):
        x,y,z=xyz.transpose(2,0,1)
        target=(x>-.09)&(x<.42)&(y>1)&(y<1.5)&(abs(z-.92)<.0014)
        if target.sum()<100:
            rows.append(dict(step=n,warning=None))
            continue
        c,l,a=rectangle(xyz[target])
        top,lower=visible_layers(xyz,c,.16,.92,.90)
        if n==0:
            assert top>.01
            ref=top
            init=lower
        change=(lower-init)/ref
        rows.append(dict(step=n,top_cm2=round(top*1e4,2),lower_cm2=round(lower*1e4,2),
                         extra_fraction=round(change,4),warning=bool(change>=.10)))
    return rows


if __name__=='__main__':
    ref=root.parent/'llm4robot-continual-20261206/rounds'
    dirs=[root/'runs/eval'/('L3-03_'+tag) for tag in ('sol02','contact01')]
    for i in range(1,6):
        item,=(r for r in json.loads((ref/f'{i:02}.json').read_bytes()) if r['task']=='L3-03')
        dirs.append(Path(item['native_artifact']))
    print(json.dumps({d.name:replay(d) for d in dirs},indent=2))
