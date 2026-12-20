"""Development-only L3-02 initial engagement. All manipulation stays native."""
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
import json
import os
from unittest.mock import patch

import numpy as np

from .r5_kinematics import matrix
from .r5_material import profile


def start_profile(task):
    if task != 'L3-02':
        return 'original'
    default = 'one_turn' if profile(task) == 'studmax' else 'original'
    name = os.environ.get('R5_NUT_START', default)
    if name not in ('original', 'one_turn'):
        raise ValueError('R5_NUT_START must be original or one_turn')
    return name


def one_turn_layout(layout, scene):
    """Split the assembly transform into two disjoint child transforms."""
    if layout['task_id'] != 'L3-02' or len(layout['operations']) != 1:
        raise ValueError('expected an archived L3-02 assembly layout')
    op, = layout['operations']
    body, nut = (scene['tracked'][k] for k in ('anchor','nut'))
    root = '/World/L2/anchor_assembly'
    if (op['roots'] != [root] or body['path'] != root+'/AnchorBody'
            or nut['path'] != root+'/Nut' or scene['runtime_sha256'] != layout['base_runtime_sha256']):
        raise ValueError('unexpected assembly or layout source')
    # The input poses already include the archived shift and yaw.
    axis = matrix(body['pose'][3:])[:,2]
    delta = np.subtract(nut['pose'][:3],body['pose'][:3])
    bottom = float(delta@axis)
    tip, pitch = .120, .0015  # Verified again against the delivered task parameters.
    travel = tip - pitch - bottom
    if (not np.isfinite(delta).all() or np.linalg.norm(delta-bottom*axis) > 1e-6
            or abs(travel-6*pitch) > 1e-6):
        raise ValueError('unexpected baseline alignment or engagement')
    shift = travel*axis
    ops = [dict(op, roots=[body['path']]), dict(op, roots=[nut['path']],
           translation_world_m=(np.asarray(op['translation_world_m'])+shift).tolist())]
    row = dict(layout, name=layout['name']+'_one_turn', operations=ops,
               source_layout_sha256=layout['sha256'], modified_simulation=True,
               nut_start=dict(profile='one_turn', original_bottom_m=bottom,
                              shaft_tip_m=tip, pitch_m=pitch, engagement_m=pitch,
                              initial_bottom_m=tip-pitch, shift_world_m=shift.tolist()))
    del row['sha256']
    row['sha256'] = sha256(json.dumps(row, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return row


@contextmanager
def configured(task, layouts):
    """Resolve the original layout first. Install the variant only after verification."""
    if start_profile(task) == 'original':
        yield lambda config, scene: config
        return
    from robot_tasks.tasks.bench import video_reference
    original_layout, delivery = layouts.layout, video_reference.apply_delivery
    variants = {}

    def choose(raw):
        key = raw.get('initial_layout')
        return variants[key] if key in variants else original_layout(raw)

    def setup(config, scene):
        layout = one_turn_layout(original_layout(config.raw['task']), scene)
        variants[layout['name']] = layout
        raw = dict(config.raw['task'], initial_layout=layout['name'])
        actual = layouts.scene_record(raw)['tracked']
        a, b = actual['anchor']['pose'], actual['nut']['pose']
        relative = matrix(a[3:]).T @ np.subtract(b[:3],a[:3])
        if not np.allclose(relative, [0., 0., layout['nut_start']['initial_bottom_m']],
                           rtol=0, atol=1e-6):
            raise ValueError('one-turn layout verification failed')
        return replace(config, raw=dict(config.raw, task=raw))

    def describe(spec, raw):
        result = delivery(spec, raw)
        layout = variants.get(raw.get('initial_layout'))
        if layout is None:
            return result
        start = layout['nut_start']
        params = result.parameters
        if (params['shaft_tip_z'] != start['shaft_tip_m'] or params['thread_pitch_m'] != start['pitch_m']
                or abs(params['initial_nut_bottom_z'] - start['original_bottom_m']) > 1e-6):
            raise ValueError('unexpected native thread dimensions')
        return replace(result, parameters=dict(params, initial_nut_bottom_z=start['initial_bottom_m']))

    with patch.object(layouts,'layout',choose), patch.object(video_reference,'apply_delivery',describe):
        yield setup
