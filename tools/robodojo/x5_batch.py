"""Use the original manifest and scheduling rules with a separately validated X5 policy."""
from pathlib import Path
import hashlib
import json
import sys

import trial

original_validate = trial.validate


def validate(result, job, tag):
    original_validate(result, job, tag)
    if (result.get('backend') != 'simpleharness-x5'
            or result.get('camera_source') != 'benchmark_config_and_urdf'
            or result['step'] != result['verdict']['step']):
        raise ValueError('Inconsistent X5 policy receipt')


def main():
    if not Path.cwd().name.startswith('robodojo-x5-'):
        raise ValueError('Use a separate X5 campaign directory')
    trial.PROMPT = Path(__file__).with_name('x5_prompt.txt').read_text()
    trial.HASH = hashlib.sha256(trial.PROMPT.encode()).hexdigest()
    trial.validate = validate
    if len(sys.argv) == 1:
        import queue_trials
        queue_trials.TRIAL = Path(__file__).resolve()
        queue_trials.main()
        return
    idx, slot, tag, *extra = sys.argv[1:]
    job = json.loads(Path('manifest.json').read_text())[int(idx)]
    if extra:
        layout, digest = extra
        if int(layout)-job['layout'] not in (0, 20):
            raise ValueError('Unexpected layout')
        job.update(layout=int(layout), layout_sha256=digest)
    trial.run(job, int(slot), tag)


if __name__ == '__main__':
    main()
