"""Shared-v1 RoboDojo queue and child entry. Keep the frozen X5 scripts intact."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.campaign import campaign, grip_profile, validate_shared


def planner_route(folder):
    """Opt in per campaign. Keep proxy credentials outside the experiment tree."""
    path = Path.home()/'.config'/'simpleharness'/folder.name/'planner-proxy'
    try:
        owner = path.stat()
        if owner.st_uid != os.getuid() or owner.st_mode & 0o077:
            return {}
        address = path.read_text().strip()
        endpoint = urlsplit(address)
        if endpoint.scheme != 'http' or endpoint.hostname != '127.0.0.1' or not endpoint.port:
            return {}
        with socket.create_connection((endpoint.hostname, endpoint.port), timeout=1):
            pass
    except (OSError, ValueError):
        return {}
    return {key: address for key in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY',
                                     'http_proxy','https_proxy','all_proxy')}


def main():
    folder = Path.cwd()
    expected = campaign(folder,'robodojo')
    sys.path.insert(0,str(ROOT/'tools/robodojo'))
    import trial
    original = trial.validate

    def validate(result,job,tag):
        original(result,job,tag)
        validate_shared('robodojo',result,grip_profile(folder.name))

    trial.PROMPT = (ROOT/'tools/robodojo/x5_prompt.txt').read_text()
    trial.HASH = sha256(trial.PROMPT.encode()).hexdigest()
    trial.validate = validate
    if (folder/'pause').exists():
        raise SystemExit('Campaign paused')
    if len(sys.argv)==1:
        import queue_trials
        queue_trials.TRIAL = Path(__file__).resolve()
        queue_trials.main()
        return
    idx,slot,tag,layout,digest = sys.argv[1:]
    job = json.loads((folder/'manifest.json').read_text())[int(idx)]
    if int(layout)-job['layout'] not in (0,20) or not tag.isalnum():
        raise ValueError('Unexpected layout or tag')
    job.update(layout=int(layout),layout_sha256=digest)
    cli,remote = trial.ssh(int(slot))
    cmd = f'cd {shlex.quote(remote)}/../.. && python -B -m experiments.campaign check {folder.name}'
    check = json.loads(subprocess.check_output(cli+[cmd],timeout=70))
    if check!=expected:
        raise ValueError('Remote RoboDojo policy mismatch')
    if not (folder/'pause').exists():
        route = planner_route(folder)
        if route:
            original_planner = trial.planner
            def routed_planner(*args, **kwargs):
                planner = original_planner(*args, **kwargs)
                planner.env.update(route)
                print('Using campaign-local planner proxy', flush=True)
                return planner
            trial.planner = routed_planner
        trial.run(job,int(slot),tag)


if __name__=='__main__':
    main()
