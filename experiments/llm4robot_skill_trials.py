"""Run the five R5 tasks (one-pitch studmax L3-02) with optional, auditable prompt skills."""

import argparse
from contextlib import contextmanager
import hashlib
import math
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from experiments.dojo_batch import planner_route
from simpleharness.core.codex_stream import CodexPlanner
from simpleharness.core.episode import adapter_digest, core_digest
from simpleharness.core.skills import MODES, VARIANTS, digest, load_variant


ROOT = Path(__file__).resolve().parents[1]
CLIENT = ROOT / 'runs' / 'llm4robot8-20261218'
TASKS = ('L1-04', 'L2-01', 'L2-02', 'L3-02', 'L3-03')
GROUPS = dict(zip('ABCDEFGH', MODES, strict=True))
SETTINGS = dict(R5_STAGE='I', SH_HARNESS='shared-v1', R5_POLICY_TURNS='40',
                R5_POLICY_SECONDS='4800',
                R5_MAX_DECISIONS='120', R5_GOAL_CHECK='1')


def task_settings(task):
    """Keep release settings for the other four tasks; all groups share one nut reset."""
    if task not in TASKS:
        raise ValueError(task)
    if task == 'L3-02':
        return dict(R5_SUITE='december', R5_DEV_SEED='73000',
                    R5_CONTACT_PROFILE='studmax', R5_NUT_START='one_turn')
    return dict(R5_SUITE='original16', R5_DEV_SEED='0',
                R5_CONTACT_PROFILE='stock', R5_NUT_START='original')


@contextmanager
def configuration_env(settings):
    saved = {key: os.environ.get(key) for key in settings}
    os.environ.update(settings)
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def fixed_configs(trial_config, mode, variant='static'):
    if variant not in VARIANTS or (variant == 'astra' and mode != 'executable'):
        raise ValueError('Astra trials use group E (full Skill)')
    # Resolve the environment-dependent legacy flags once, before creating worker threads.
    configs = {}
    for task in TASKS:
        settings = task_settings(task)
        seed = int(settings['R5_DEV_SEED'])
        with configuration_env(settings):
            actual, flags = trial_config(task, seed)
        if actual != seed:
            raise ValueError('Unexpected seed for ' + task)
        fields = dict(item.split('=', 1) for item in flags.split())
        for key, value in settings.items():
            if key not in fields and key == 'R5_SUITE':
                flags += f' {key}={value}'
            elif fields.get(key) != value:
                raise ValueError(f'Unexpected {key} for {task}')
        if variant != 'static':
            flags += f' SH_SKILL_VARIANT={variant}'
        configs[task] = (seed, f'{flags} SH_SKILL_MODE={mode}')

    def config(task, seed=None):
        if seed is not None and seed != configs[task][0]:
            raise ValueError('Wrong seed for ' + task)
        return configs[task]
    return config


def validate_nut(layout, material, generation, effective, settings):
    start = layout['nut_start']
    expected = dict(static=.25, dynamic=.20, combine='average')
    def matches(values, combine):
        return (values['combine'] == combine and
                all(math.isclose(values[k], expected[k], abs_tol=1e-6) for k in ('static','dynamic')))
    if not (settings['seed'] == int(task_settings('L3-02')['R5_DEV_SEED'])
            and layout['task_id'] == 'L3-02' and layout['modified_simulation'] is True
            and effective['task']['initial_layout'] == layout['name']
            and effective['runtime']['seed'] == settings['seed']
            and start['profile'] == 'one_turn'
            and math.isclose(start['pitch_m'], .0015, abs_tol=1e-8)
            and math.isclose(start['engagement_m'], .0015, abs_tol=1e-8)
            and math.isclose(start['shaft_tip_m']-start['initial_bottom_m'], .0015, abs_tol=1e-8)
            and material['profile'] == 'studmax' and material['robot_profile'] == 'stock'
            and material['modified_simulation'] is True and matches(material['original'], 'average')
            and matches(material['actual'], 'max') and matches(material['nut'], 'average')
            and generation['modified_simulation'] is True
            and generation['contact_profile'] == 'studmax' and generation['nut_start_profile'] == 'one_turn'
            and generation['nut_start'] == start and generation['layout_sha256'] == layout['sha256']
            and generation['contact_sha256'] == material['sha256']
            and material['sha256'] == hashlib.sha256((ROOT / 'simpleharness/adapters/llm4robot/assets/r5_stud_max.usda').read_bytes()).hexdigest()):
        raise ValueError('Unexpected L3-02 layout or contact')
    return dict(modified_simulation=True, engagement_m=start['engagement_m'], contact_profile='studmax',
                nut_start_profile='one_turn', layout_sha256=layout['sha256'], contact_sha256=material['sha256'])


def read_json(path):
    return json.loads(path.read_bytes())


class FastPlanner(CodexPlanner):
    def __init__(self, planner, path):
        super().__init__(planner.prompt, planner.workspace, planner.model, planner.env,
                         binary=planner.binary, effort=planner.effort, config=planner.config, fast=True)
        self.receipt = path / 'service.json'

    def __call__(self, snapshot, cancel, deadline):
        with_stream = super().__call__(snapshot, cancel, deadline)
        try:
            for part in with_stream:
                if not self.receipt.exists():
                    service = dict(model=self.model, reasoning_effort=self.effort, service_tier=self.service_tier)
                    self.receipt.write_text(json.dumps(service, indent=2) + '\n')
                yield part
        finally:
            with_stream.close()


def configure_batch(output, mode, port=7803, variant='static'):
    hosts = read_json(ROOT / 'runs' / 'robotwin30-20261220' / 'hosts.local.json')
    host = read_json(CLIENT / 'host.local.json')
    match = next(row for row in hosts if (row['host'], row['port']) == (host['host'], port))
    for key in list(os.environ):
        if key.startswith('R5_'):
            del os.environ[key]
    os.environ.update(SETTINGS, R5_KNOWN_HOSTS=match['known_hosts'])
    route = planner_route(ROOT / 'runs' / 'robodojo-shared-grip-settle-20261222')
    if route:
        os.environ.update(route)
    sys.path.insert(0, str(CLIENT))
    import batch

    batch.root = output
    batch.ssh[-3:] = ['-p', str(port), match['host']]
    batch.base = (output / 'remote').read_text().strip()
    if not batch.base.startswith('/vepfs-C区/zijian/simpleharness-biforge-'):
        raise ValueError('Unexpected simulator checkout')
    batch.trial_config = fixed_configs(batch.trial_config, mode, variant)
    return batch


def check_generation(generation, metadata, prompt):
    expected = dict(core_sha256=core_digest(), adapter_sha256=adapter_digest('llm4robot'),
                    model_requested='gpt-6.2-sol', reasoning_effort='high', benchmark='llm4robot',
                    max_decisions=120, policy_turns=40, policy_budget_s=4800, ablation='I',
                    depth=True, skill=metadata['skill'], guide_sha256=digest(prompt))
    if metadata['skill']:
        expected['task_skill'] = {key: metadata[key] for key in (
            'task', 'skill', 'mode', 'version', 'markdown_sha256', 'helpers_sha256')}
    mismatches = [key for key, value in expected.items() if generation.get(key) != value]
    if mismatches or not generation.get('turns'):
        raise ValueError(f'Unverified generation fields: {mismatches}')


def run_trial(batch, task, group, tag, gpu, *, fast=False):
    profile = task_settings(task)
    seed = int(profile['R5_DEV_SEED'])
    batch.trial(task, gpu, tag, seed=seed)
    directory = batch.root / f'{task}_{tag}'
    remote = shlex.quote(f'{batch.base}/runs/eval/{directory.name}')
    for name in ('generation.json', 'effective_config.json', 'initial_layout.json', 'stud_material.json'):
        cmd = f'cd {remote} && if test -f {name}; then cat {name}; fi'
        data = subprocess.check_output(batch.ssh + [cmd], timeout=45)
        if data:
            (directory / name).write_bytes(data)
    result = read_json(directory / 'result.json')
    generation = read_json(directory / 'generation.json')
    metadata = read_json(directory / 'skill.json')
    prompt = (directory / 'prompt.txt').read_text()
    check_generation(generation, metadata, prompt)
    if fast:
        service = read_json(directory / 'service.json')
        if service != dict(model='gpt-6.2-sol', reasoning_effort='high', service_tier='priority'):
            raise ValueError(f'Unverified Fast service in {directory.name}')
    if (metadata['group'] != group or metadata['task'] != task
            or digest(prompt) != metadata['planner_prompt_sha256']
            or result['task_id'] != task or result['evaluation_validity'] != 'valid'
            or result['status'] != 'finished' or type(result['success']) is not bool):
        raise ValueError(f'Unverified receipt {directory.name}')
    settings = read_json(directory / 'settings.json')
    flags = dict(item.split('=', 1) for item in settings['flags'].split())
    if (settings['seed'] != seed or any(flags.get(k) != v for k,v in profile.items())
            or flags.get('SH_SKILL_MODE') != GROUPS[group]
            or flags.get('SH_SKILL_VARIANT', 'static') != metadata.get('variant', 'static')):
        raise ValueError('Unverified settings in ' + directory.name)
    receipt = dict(task=task, group=group, variant=metadata.get('variant', 'static'),
                   seed=seed, suite=profile['R5_SUITE'], success=result['success'],
                   turns=generation['turns'], steps=generation['step'],
                   termination=result['termination_reason'], skill=metadata['skill'])
    if task == 'L3-02':
        receipt.update(validate_nut(read_json(directory / 'initial_layout.json'),
                                    read_json(directory / 'stud_material.json'), generation,
                                    read_json(directory / 'effective_config.json'), settings))
        c = result['assessment']['metrics']['criteria']
        receipt['rotation_and_detachment'] = bool(c['rotation_witness'] and c['nut_detached'])
    if fast:
        receipt['service_tier'] = service['service_tier']
    (directory / 'verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print('Verified', directory.name, receipt, flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('tag')
    parser.add_argument('group', choices=GROUPS)
    parser.add_argument('tasks', nargs='+', choices=TASKS)
    parser.add_argument('--gpus', nargs='+', type=int, required=True)
    parser.add_argument('--fast', action='store_true')
    parser.add_argument('--variant', choices=VARIANTS, default='static')
    parser.add_argument('--port', type=int, choices=(7803, 17459), default=7803)
    args = parser.parse_args()
    if args.variant == 'astra' and args.group != 'E':
        parser.error('--variant astra requires group E (full Skill)')
    if (len(set(args.tasks)) != len(args.tasks) or len(args.gpus) > len(args.tasks)
            or len(set(args.gpus)) != len(args.gpus) or any(not 0 <= gpu < 8 for gpu in args.gpus)):
        parser.error('Pass distinct GPU indices from 0 to 7')
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    mode = GROUPS[args.group]
    skills = {task: load_variant(task, mode, args.variant) for task in args.tasks}
    batch = configure_batch(folder, mode, args.port, args.variant)
    cmd = f'cd {shlex.quote(batch.base)} && sha256sum --quiet -c source.sha256 && cat source.sha256'
    if subprocess.check_output(batch.ssh + [cmd], timeout=60) != (folder / 'source.sha256').read_bytes():
        raise ValueError('Remote file manifest differs from the local run snapshot')
    original_planner = batch.planner

    def skill_planner(directory, model, prompt):
        task = directory.name.partition('_')[0]
        skill = skills[task]
        if ('\n## Task Skill\n' in prompt) != (skill is not None):
            raise ValueError(f'Unexpected skill injection for {task}')
        metadata = dict(task=task, group=args.group, variant=args.variant, skill=skill is not None, mode=mode,
                        fast=args.fast, simulator_port=args.port,
                        planner_prompt_sha256=digest(prompt))
        if skill:
            (directory / 'SKILL.md').write_text(skill.markdown)
            (directory / 'skill-metadata.json').write_text(json.dumps(skill.metadata, indent=2) + '\n')
            metadata.update(skill.receipt())
        (directory / 'skill.json').write_text(json.dumps(metadata, indent=2) + '\n')
        planner = original_planner(directory, model, prompt)
        return FastPlanner(planner, directory) if args.fast else planner

    batch.planner = skill_planner

    def queue(gpu, selected):
        failures = []
        for task in selected:
            try:
                run_trial(batch, task, args.group, args.tag, gpu, fast=args.fast)
            except Exception as exc:
                failures.append(task)
                print(f'{task} failed on GPU {gpu}: {exc!r}', flush=True)
        return failures

    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        futures = [pool.submit(queue, gpu, args.tasks[index::len(args.gpus)])
                   for index, gpu in enumerate(args.gpus)]
        failures = [task for future in futures for task in future.result()]
    if failures:
        raise SystemExit('Unverified episodes: ' + ', '.join(failures))


if __name__ == '__main__':
    main()
