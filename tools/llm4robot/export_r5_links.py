"""Export static R5a geometry. Does not read episodes, tasks or base poses."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tomllib
from xml.etree import ElementTree

import numpy as np


def vector(node, key):
    return [float(x) for x in node.attrib[key].split()]


def export(profile, collision):
    config = tomllib.loads(profile.read_text())
    urdf = profile.parent / config['asset']['path']
    root = ElementTree.parse(urdf)
    chain = config['kinematics']
    parent = chain['base_link']
    shapes = json.loads(collision.read_text())['spheres']
    joints, links = [], [parent]
    for name in chain['joint_names']:
        joint = root.find(f"joint[@name='{name}']")
        if joint.get('type') != 'revolute' or joint.find('parent').get('link') != parent:
            raise ValueError(f'unexpected R5 chain at {name}')
        origin = joint.find('origin')
        axis = vector(joint.find('axis'), 'xyz')
        limits = config['operating_limits'][name]
        if (limits['lower'], limits['upper']) != (-2.5,2.5):
            raise ValueError('check the analytic R5 IK limits')
        joints.append(dict(xyz=vector(origin,'xyz'), rpy=vector(origin,'rpy'), axis=axis))
        parent = joint.find('child').get('link')
        links.append(parent)
    tcp = chain['tcp_pose_wxyz']
    if parent!='link6' or len(joints)!=6 or not np.allclose(tcp,[.14,0,0,1,0,0,0]):
        raise ValueError('expected R5a link6 and simulation TCP')
    # Last link, wrist mounts and moving fingers come from r5_hand.json.
    balls = [[[ *v['center'],v['radius']] for v in shapes[name] if v['radius']>0]
             for name in links[:-1]]
    return dict(urdf_sha256=sha256(urdf.read_bytes()).hexdigest(),
                spheres_sha256=sha256(collision.read_bytes()).hexdigest(),
                joints=joints, tcp=tcp[:3], spheres=balls)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', type=Path)
    parser.add_argument('collision', type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.profile,args.collision),separators=(',',':'),allow_nan=False))
