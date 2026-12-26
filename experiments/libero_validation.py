"""LIBERO-Pro 1.0 validation comparison with HexaShell's published no-skill protocol.

The evaluation key is a variant and its initial state. No test-set, learning,
diagnostic or best-of-N substitutions. The simulator alone supplies success.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import re

from experiments.audit import check_shared, require
from experiments.libero_regression import digest

LIMITS = {'spatial': 220, 'object': 280, 'goal': 300, '10': 520}
PERTURBATIONS = ('swap', 'object', 'lan', 'task')
EMPTY = {'libero_10_object_t4','libero_spatial_task_t3','libero_spatial_task_t7','libero_10_task_t2'}
SEEDS = range(10, 20)
BASELINE = {'spatial': 326, 'object': 328, 'goal': 306, '10': 262}
CAMERAS = {
    'LIBERO_Tabletop_Manipulation': 'dualauto',
    'LIBERO_Floor_Manipulation': 'floor',
    'LIBERO_Living_Room_Tabletop_Manipulation': 'living',
    'LIBERO_Kitchen_Tabletop_Manipulation': 'dualauto',
    'LIBERO_Study_Tabletop_Manipulation': 'fixed_mount_B',
}


@dataclass(frozen=True)
class Case:
    base: str
    variant: str
    index: int
    seed: int

    @property
    def suite(self):
        return f'libero_{self.base}_{self.variant}'

    @property
    def task(self):
        return f'{self.suite}_t{self.index}'

    @property
    def key(self):
        return f'{self.task}_s{self.seed}'


def roster():
    # Keep variants interleaved so a partial batch is not just a single suite.
    return {c.key: c for seed in SEEDS for i in range(10)
            for v in PERTURBATIONS for b in LIMITS
            if (c := Case(b,v,i,seed)).task not in EMPTY}


def manifest(root, task_map):
    """Use the instruction in the installed BDDL. Its filename can describe a different task."""
    root = Path(root)
    assets = {}
    result = {}
    for key, c in roster().items():
        if c.task not in assets:
            names = task_map[c.suite]
            require(len(names)==10 and len(set(names))==10, c.suite)
            stem = names[c.index]
            require(Path(stem).name==stem and bool(stem),c.task)
            bddl = root/'bddl_files'/c.suite/(stem+'.bddl')
            state = root/'init_files'/c.suite/(stem+'.pruned_init')
            text = bddl.read_text()
            language = re.findall(r'\(:language\s+([^)]+)\)',text)
            problem = re.search(r'\(problem\s+([^\s)]+)',text,re.I)
            require(len(language)==1 and language[0].strip() and problem and
                    problem[1] in CAMERAS and state.stat().st_size>0, c.task)
            assets[c.task] = dict(bddl_name=bddl.name,bddl_sha256=digest(bddl),
                init_sha256=digest(state),instruction=language[0].strip(),
                camera_key=CAMERAS[problem[1]])
        result[key] = dict(key=key,task=c.task,suite=c.suite,index=c.index,seed=c.seed,
            init_index=c.seed,control=LIMITS[c.base],variant=c.variant,**assets[c.task])
    return result


def score(receipts):
    """Validate the identity and budget of each native result before aggregating.

    Accept (key, result) pairs rather than a dict so that duplicates cannot
    overwrite failures. This is the last stage after trajectory verification.
    """
    cases = roster()
    seen = set()
    by_base = defaultdict(list)
    per_seed = defaultdict(Counter)
    profile = None
    for key, r in receipts:
        require(key in cases and key not in seen, key)
        c = cases[key]
        seen.add(key)
        require(r['benchmark']=='libero-pro' and r['suite']==c.suite and
                type(r['task']) is int and r['task']==c.index and
                type(r['seed']) is int and r['seed']==c.seed and r['step_limit']==LIMITS[c.base],key)
        require(r['model']=='gpt-6-astra' and r['service_tier']=='priority' and
                r['initial_detail'] is True and r['depth'] is True and
                r['camera_source']=='checked_fit' and r['capabilities'].get('precision_motion') is True and
                r['capabilities'].get('compartments') is True and
                re.fullmatch('[0-9a-f]{64}',r.get('precision_sha256') or ''),key)
        require(r['status']=='completed' and type(r['success']) is bool and
                r['reason'] in ('finish','native_end','time_limit','reply_limit') and
                (not r['success'] or r['reason']=='native_end') and
                r['replies']==40 and r['budget_s']==7200 and type(r['turns']) is int and
                1<=r['turns']<=40 and (r['reason']!='reply_limit' or r['turns']==40),key)
        # check_shared rejects mixed budgets. Keep that invariant within each base
        # and separately compare all policy choices across the four budgets.
        current = {k:r[k] for k in ('model','service_tier','initial_detail','core_sha256',
            'adapter_sha256','worker_sha256','guide_sha256','layout_sha256','precision_sha256',
            'capabilities','depth','camera_source')}
        require(profile is None or current==profile,'mixed LIBERO policy profiles')
        profile = current
        by_base[c.base].append(r)
        per_seed[c.seed][r['success']] += 1
    for group in by_base.values():
        check_shared(group)
    total = sum(r['success'] for group in by_base.values() for r in group)
    complete = len(seen)==len(cases)
    return dict(finished=len(seen),passed=total,planned=len(cases),
                by_base={b:[sum(r['success'] for r in by_base[b]),len(by_base[b])] for b in LIMITS},
                by_seed={k:[v[True],sum(v.values())] for k,v in sorted(per_seed.items())},
                target=sum(BASELINE.values())+1,
                exceeds_baseline=total>sum(BASELINE.values()) if complete else None)
