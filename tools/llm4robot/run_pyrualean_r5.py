"""Select the December resets or original release without changing the scorer."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ref = Path(os.environ['R5_REFERENCE'])
sys.path.extend([str(ref), str(ref/'native'), os.environ['PYRUALEAN_JOB_ROOT']])
from layouts import digest, poses
from robot_tasks import initial_layout


from dataclasses import replace
from contextlib import contextmanager, ExitStack
from unittest.mock import patch
import tempfile


@contextmanager
def restored(resolve, task, case):
    """Reconstruct the registered reset using only saved placement inputs."""
    number = case['seed'] - 72999
    record = ref/'rounds'/f'{number:02d}.json'
    if number < 1 or not record.is_file():
        raise ValueError('Missing archived development reset')
    entry, = (r for r in json.loads(record.read_bytes()) if r['task'] == task)
    origin = Path(entry['native_artifact'])
    if entry['seed'] != case['seed'] or not entry['eligible']:
        raise ValueError('Wrong reference')
    old = json.loads((origin/'effective_config.json').read_bytes())['task']
    with ExitStack() as stack:
        if task == 'L3-03':
            update = {'stacked_book_offset_x_m': case['definition']['offset_x']}
        elif task == 'L1-03':
            from robot_tasks.tasks.bench import initial_placement as hat
            profile = old['initial_placement_profile']
            update = {'initial_placement_profile': profile, 'initial_placement_variant': case['seed']}
            data = json.loads(hat.PROFILES[profile].read_bytes())
            variants = data['tasks'][task]['variants']
            groups = [g | {'delta_m': case['definition']['translation']} for g in variants[0]['groups']]
            variants.append(dict(variant=case['seed'], seed=case['seed'], sampling_attempt=0,
                                 groups=groups, rotations=[]))
            path = Path(stack.enter_context(tempfile.TemporaryDirectory()))/'hat.json'
            path.write_text(json.dumps(data))
            stack.enter_context(patch.dict(hat.PROFILES, {profile: path}))
        else:
            layout = json.loads((origin/'initial_layout.json').read_bytes())
            if layout['name'] != case['layout'] or layout['base_runtime_sha256'] != case['runtime_sha256']:
                raise ValueError('Layout source mismatch')
            update = {'initial_layout': case['layout']}
            fallback = initial_layout.layout
            def choose(raw):
                return layout if raw.get('initial_layout') == case['layout'] else fallback(raw)
            stack.enter_context(patch.object(initial_layout, 'layout', choose))
            # Bottle closure repair in the native host returns before its generic
            # layout transform. Keep its repaired cap in the translated assembly.
            if task == 'L3-01':
                original = initial_layout.scene_record
                def shifted(raw):
                    row = original(raw)
                    if raw.get('initial_layout') == layout['name']:
                        for item in row['tracked'].values():
                            delta = initial_layout.delta_for(item['path'], layout)
                            item['pose'] = list(initial_layout.transform_pose(
                                delta @ initial_layout.pose_transform(item['pose'])))
                            if 'native_world_matrix' in item:
                                item['native_world_matrix'] = (delta @ item['native_world_matrix']).tolist()
                    return row
                stack.enter_context(patch.object(initial_layout, 'scene_record', shifted))
        if any(old[k] != v for k, v in update.items()):
            raise ValueError('Wrong reset parameters')
        def selected(name, **kwargs):
            registry = name + '_v3' if name in ('L1-03', 'L3-04') else name
            spec, config = resolve(registry, **kwargs)
            return spec, replace(config, raw=config.raw | {'task': config.raw['task'] | update})
        yield selected


def original_config(resolve, args):
    """Use the release settings directly, including its per-task gravity setting."""
    root = ref.parent/'PhysLadder'
    entries = json.loads((root/'configs/benchmark/experiments.json').read_bytes())['experiments']
    entry, = (r for r in entries if r['id']==args.task and '_' not in r['id'])
    if (args.seed != entry['seed'] or args.layout != 'baseline' or
            args.native_wall_s != entry['wall_time_s'] or
            os.environ.get('R5_CONTACT_PROFILE') != 'stock' or
            os.environ.get('R5_NUT_START') != 'original'):
        raise ValueError('Expected original release settings')
    spec, config = resolve(args.task, depth=True)
    instruction = config.raw['task']['instruction']
    if (spec.default_config.resolve() != (root/entry['config']).resolve() or
            instruction.strip() != entry['instruction'].strip()):
        raise ValueError('Release configuration or instruction mismatch')
    config = spec.factory.prepare_config(config)
    runtime = dict(config.raw['runtime'], seed=args.seed, max_wall_time_s=args.native_wall_s)
    return spec, replace(config, instruction=instruction, seed=args.seed,
                         raw=dict(config.raw, runtime=runtime), max_wall_time_s=args.native_wall_s)


def main():
    task = sys.argv[sys.argv.index('--task')+1]
    import importlib.util
    spec = importlib.util.spec_from_file_location('native_r5', ref/'native/run_pyrualean_r5.py')
    native = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = native
    spec.loader.exec_module(native)
    if os.environ.get('R5_COLLECT') == '1':
        from collect_calibration import collect
        native.run_model = collect
    elif os.environ.get('R5_PAIR_CHECK') == '1':
        from check_pair import check
        native.run_model = check
    elif '--smoke' in sys.argv and os.environ.get('R5_GRIP_CHECK') == '1':
        from simpleharness.adapters.llm4robot.r5 import run_policy
        def check_grip(*args, **kwargs):
            result = run_policy(*args, **kwargs)
            if result['stop_reason'] != 'finish' or not result['grip_feedback']:
                raise RuntimeError('Incomplete gripper feedback smoke test')
            return dict(result, status='engineering_check', runtime='r5_grip_check')
        native.run_model = check_grip
    elif '--smoke' not in sys.argv:
        if os.environ.get('SH_HARNESS') == 'shared-v1':
            from simpleharness.adapters.llm4robot.policy import run_policy
        else:
            from simpleharness.adapters.llm4robot.r5 import run_policy
        native.run_model = run_policy
    if os.environ.get('R5_SUITE') == 'original16':
        native.configure = lambda args: original_config(native.resolve_task, args)
        return native.main()
    output = Path(sys.argv[sys.argv.index('--output')+1]).resolve()
    from simpleharness.adapters.llm4robot.r5_nut_start import start_profile
    with development_reset(native.resolve_task, task, output) as (verify, contact):
        native.resolve_task = verify
        if contact!='stock' or start_profile(task)!='original':
            policy = native.run_model
            def tagged(*args,**kwargs):
                meta = dict(contact_profile=contact, modified_simulation=True,
                            nut_start_profile=start_profile(task))
                if contact!='stock':
                    file = 'stud_material.json' if contact=='studmax' else 'finger_material.json'
                    meta['contact_sha256'] = json.loads((output/file).read_bytes())['sha256']
                if meta['nut_start_profile']=='one_turn':
                    layout = json.loads((output/'initial_layout.json').read_bytes())
                    meta.update(nut_start=layout['nut_start'], layout_sha256=layout['sha256'])
                return dict(policy(*args,**kwargs), **meta)
            native.run_model = tagged
        return native.main()


@contextmanager
def development_reset(resolve, task, output):
    """Apply one verified reset and contact profile around the entire native run."""
    protocol = json.loads((ref/'protocol.json').read_bytes())
    record, = (r for r in protocol['tasks'] if r['task'] == task)
    data = (ref/'layouts'/f'{task}.json').read_bytes()
    if sha256(data).hexdigest() != record['layout_sha256']:
        raise ValueError('Changed layout file')
    seed = int(os.environ['PYRUALEAN_SEED'])
    case, = (c for c in json.loads(data)['development'] if c['seed'] == seed)
    from simpleharness.adapters.llm4robot.r5_nut_start import configured as nut_start
    with restored(resolve, task, case) as selected, nut_start(task, initial_layout) as setup:
        def verify(name, **kwargs):
            spec, config = selected(name, **kwargs)
            scene = initial_layout.scene_record(config.raw['task'])
            if (name != task or sha256(spec.default_config.read_bytes()).hexdigest() != case['config_sha256']
                    or scene['runtime_sha256'] != case['runtime_sha256']
                    or digest(poses(scene)) != case['pose_sha256']):
                raise ValueError('Mismatched native scene')
            return spec, setup(config,scene)
        from simpleharness.adapters.llm4robot.r5_material import configured
        with configured(task, output) as contact:
            yield verify, contact


if __name__ == '__main__':
    raise SystemExit(main())
