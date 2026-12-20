"""Restore the archived L2-01 overlay in the project, verifying all native sources."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess

root = Path(__file__).resolve().parents[2]
base = root.parent
target = root/'deps/marker'
lab = base/'physladder-experiments'
experiment = base/'llm4robot-continual-20261206'
row, = (r for r in json.loads((experiment/'rounds/01.json').read_text()) if r['task']=='L2-01')
manifest = json.loads((Path(row['native_artifact'])/'manifest.json').read_text())
code = target/'src/robot_tasks'
if not target.exists():
    target.mkdir(parents=True)
    shutil.copytree(base/'PhysLadder/src', target/'src', ignore=shutil.ignore_patterns('__pycache__'))
    for name in ('assets', 'build', 'configs'):
        (target/name).symlink_to(base/'PhysLadder'/name)
    patch = lab/'aspire_r5_20261112/marker_reposition_validation/L2-01_marker_payload.patch'
    subprocess.run(['patch', '--batch', '-p1'], input=patch.read_bytes(), cwd=target, check=True)
for name in ('tasks/bench/native_geometry.py','tasks/bench/scoring_l1.py'):
    source = lab/'l3_bottle_pr_control_fix/pr_001/source/src/robot_tasks'/name
    if sha256(source.read_bytes()).hexdigest() != manifest['source_sha256'][name]:
        raise ValueError(name)
    if sha256((code/name).read_bytes()).hexdigest() != manifest['source_sha256'][name]:
        shutil.copyfile(source, code/name)
for name, expected in manifest['source_sha256'].items():
    if sha256((code/name).read_bytes()).hexdigest() != expected:
        raise ValueError(name)
print('L2-01 verified', len(manifest['source_sha256']), 'sources')
launcher = (base/'EvoHarness/runs/acquisition/physical-api-adoption-20261205/run_episode.sh').read_text()
old = 'benchmark="$followup/l2_01/native_payload_overlay_v1"'
if launcher.count(old) != 1:
    raise ValueError('Unrecognized launcher')
(target/'launch.sh').write_text(launcher.replace(old, 'benchmark="$root/deps/marker"'))
