"""Prepare independent shared-v1 directories and check dependencies without running a trial."""
from functools import lru_cache
from hashlib import sha256
import json
import os
import re
import shutil
import subprocess
import sys

from experiments.audit import check_shared
from simpleharness.adapters.robotwin.ablation import basic_api, condition
from simpleharness.core.episode import ROOT, COMMON, GUIDE, adapter_digest, core_digest, program

SOURCES = dict(robodojo='robodojo-x5-340-20261221',robotwin='robotwin30-20261220')


def grip_profile(name):
    return name.startswith('robodojo-shared-grip-')


@lru_cache(maxsize=4)
def identity(bench,grip=False,group='full'):
    if group=='basic' and bench=='robotwin' and not grip:
        script,guide = basic_api(program(),GUIDE)
        return dict(identity(bench),coordination=group,
                    worker_sha256=sha256(script.encode()).hexdigest(),
                    guide_sha256=sha256((COMMON+guide).encode()).hexdigest())
    if group!='full':
        raise ValueError('Unsupported campaign condition')
    if grip:
        if bench != 'robodojo':
            raise ValueError('X5 grip estimates require RoboDojo')
        from simpleharness.adapters.robodojo.policy import GRIP_GUIDE, grip_digest, grip_program
        return dict(identity(bench),adapter_sha256=grip_digest(),
                    worker_sha256=sha256(grip_program().encode()).hexdigest(),
                    guide_sha256=sha256((COMMON+GRIP_GUIDE).encode()).hexdigest())
    return dict(benchmark=bench,harness_version='shared-v1',core_sha256=core_digest(),
                adapter_sha256=adapter_digest(bench),worker_sha256=sha256(program().encode()).hexdigest(),
                guide_sha256=sha256((COMMON+GUIDE).encode()).hexdigest())


def campaign(folder,bench):
    if not re.fullmatch(bench+'-shared-[a-z0-9-]+',folder.name):
        raise ValueError('Use a separate shared-v1 campaign')
    expected = identity(bench,grip_profile(folder.name),condition(folder.name))
    if json.loads((folder/'profile.json').read_text())!=expected:
        raise ValueError('Campaign and installed harness versions differ')
    return expected


def validate_shared(bench,row,grip=False,group="full"):
    check_shared([row])
    if any(row.get(key)!=value for key,value in identity(bench,grip,group).items()):
        raise ValueError('Wrong shared-v1 adapter or source revision')
    caps = row.get('capabilities',{})
    if bench=='robotwin':
        if (row.get('coordination','full') != group or caps.get('grip_measured') is not True or caps.get('grip_estimated',False) is not False
                or caps.get('sync') is not True or caps.get('depth') is not False
                or caps.get('arms') != ['left','right'] or caps.get('feedback_resolution') != 'native_step'
                or row.get('camera_source') not in ('simulator','held_out_tcp_fit')):
            raise ValueError('Unexpected RoboTwin observations or capabilities')
    if bench=='robodojo':
        if caps.get('grip_estimated',False) is not grip or caps.get('grip_measured') is not False:
            raise ValueError('Unexpected X5 grip capabilities')
        if grip and caps.get('slip_recovery') != 'next_turn':
            raise ValueError('Unexpected X5 slip recovery policy')


def dojo_model(name):
    return ROOT/'tools/aligned/dojo'/('grip_model.py' if grip_profile(name) else 'model.py')


def prepare(name,side):
    """Only create new directories. Never overwrite a previous campaign or its policy."""
    bench = name.split('-')[0]
    if bench not in SOURCES or not re.fullmatch(bench+'-shared-[a-z0-9-]+',name):
        raise ValueError('Invalid campaign name')
    if side not in ('client','host'):
        raise ValueError('Expected client or host')
    parent = ROOT/'runs'
    old = parent/SOURCES[bench]
    folder = parent/name
    folder.mkdir()
    if side=='client':
        (folder/'pause').touch()
        (folder/'manifest.json').write_bytes((old/'manifest.json').read_bytes())
        (folder/'hosts.local.json').symlink_to((old/'hosts.local.json').resolve(strict=True))
    else:
        hx = parent/'robodojo340-20261220'/'hexashell'
        (folder/'hexashell').symlink_to(hx.resolve(strict=True))
        if bench=='robodojo':
            # XPolicyLab imports model.py from the campaign policy. Keep the old
            # deployment and evaluation output completely separate.
            (folder/'ready.json').symlink_to((old/'ready.json').resolve(strict=True))
            for path,skip in [('bench',{'eval_result','XPolicyLab'}),
                              ('bench/XPolicyLab',{'policy'}),
                              ('bench/XPolicyLab/policy',{'SimpleHarness'})]:
                target = folder/path
                target.mkdir()
                for item in (old/path).iterdir():
                    if item.name=='setup_policy_server.py' and path=='bench/XPolicyLab':
                        # Python puts the real script directory first on sys.path.
                        # A link would load the legacy XPolicyLab.py and its policy.
                        shutil.copyfile(item,target/item.name)
                    elif item.name not in skip and item.name!='__pycache__':
                        (target/item.name).symlink_to(item.resolve(strict=True))
            policy = folder/'bench/XPolicyLab/policy/SimpleHarness'
            policy.mkdir()
            for file in ('deploy.py','deploy.yml','model.py'):
                source = dojo_model(name) if file=='model.py' else ROOT/'tools/robodojo/x5'/file
                (policy/file).symlink_to(source.resolve(strict=True))
    (folder/'profile.json').write_text(json.dumps(identity(bench,grip_profile(name),condition(name)),indent=2))


def preflight(name):
    """Load the actual policy under the same interpreter and import paths as the launcher."""
    folder = ROOT/'runs'/name
    bench = name.split('-')[0]
    if bench not in SOURCES:
        raise ValueError('Unknown platform')
    expected = campaign(folder,bench)
    env = dict(os.environ,OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    if bench=='robodojo':
        root = folder/'bench'
        policy = root/'XPolicyLab/policy/SimpleHarness'
        if (policy/'model.py').resolve() != dojo_model(name):
            raise ValueError('Unexpected deployed model')
        python = ROOT.parent/'pyrualean-baseline/envs/policy/bin/python'
        paths = [folder,ROOT,root,root/'XPolicyLab']
        env['SH_ROOT'] = str(folder/'episodes/offline-check')
        server = root/'XPolicyLab/setup_policy_server.py'
        if not server.is_file() or server.resolve().parent != server.parent:
            raise ValueError('Policy server must run from the current campaign')
        runner,session = ('simpleharness.adapters.robodojo.policy','GripSession') if grip_profile(name) else ('simpleharness.core.episode','RoboDojo')
        imports = (f'import sys; sys.path[0]={str(server.resolve().parent)!r}; '
                   'from setup_policy_server import eval_function_decorator; '
                   'model = eval_function_decorator("XPolicyLab.policy.SimpleHarness.model","Model"); '
                   f'from {runner} import run as shared; '
                   'policy_module = sys.modules[model.__module__]; '
                   'assert policy_module.run is shared; '
                   f'policy_module.{session}.open(None,policy_module.BENCH)')
        cwd = policy
    else:
        python = ROOT.parent/'envs/fastwam-libero-plus-eval-patched/bin/python'
        paths = [ROOT/'runs/robotwin30-20261220/runtime',ROOT/'runs/robodojo340-20261220',ROOT]
        env['ROBOTWIN_ASSETS_ROOT'] = env['ASSETS_PATH'] = str(ROOT.parent/'FastWAM/third_party/RoboTwin')
        imports = ('from simpleharness.adapters.robotwin.policy import TwinSource; '
                   'from tools.robotwin.host import P; from robotwin.config import load_task_config')
        cwd = folder
    env['PYTHONPATH'] = os.pathsep.join(map(str,paths))
    code = imports+'; from simpleharness.manipulation.aligned_motion import HexaMotion; HexaMotion('+repr(bench)+')'
    subprocess.run([python,'-B','-c',code],env=env,cwd=cwd,check=True,timeout=45,stdout=sys.stderr)
    return expected


if __name__=='__main__':
    action,name = sys.argv[1:]
    if action=='check':
        print(json.dumps(preflight(name)))
    else:
        prepare(name,action)
