"""One real planner attempt in a fresh workspace. Use archived LIBERO configuration, guard and isolated route."""
from pathlib import Path
import os, sys, json, time, subprocess, hashlib, fcntl, tempfile
os.umask(0o077)
dev=Path(__file__).resolve().parents[1]
base=dev.parent/'libero-cross-task-scaling-20261204'
root=base/'simpleharness-sol62-high-default-evidence-weak40-20261216'
sys.path[:0]=[str(root),str(base)]
work=Path(sys.argv[1]).resolve()
assert work.parent==dev/'runs' and work.is_dir()
from guard import checked_profile
checked_profile()
for directory,manifest in [(root,root/'freeze.json'),(dev,dev/'verified-sha256.json')]:
    for path,h in json.loads(manifest.read_text()).items():
        assert hashlib.sha256((directory/path).read_bytes()).hexdigest()==h
key='libero_10_task_t9_s10_dualauto'
case=work/(key+'__00')
assert not case.exists()
import baseline
for card in sorted(baseline.device_inventory(),key=lambda d:-d['free_mib']):
    gpu=card['index']
    if gpu not in range(8) or card['mig']!='Disabled' or card['free_mib']<8500 or card['utilization_percent']>85:continue
    lock=(baseline.ROOT/'config'/f'gpu{gpu}.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:lock.close();continue
    break
else:raise RuntimeError("No compatible device")
print('live slot',gpu,key,flush=True)
prefix=(root/'episode.py').read_text().split('class Monitored(')[0]
assert 'play.play_episode(' not in prefix and 'play.ArmToolkit = toolkit_for' in prefix
body=(dev/'tools/duplex_real_episode.py').read_text()
episode="__file__='episode.py'\nimport sys\nsys.path.insert(0,sys.argv[7])\nimport simpleharness\n"+prefix+body
compile(episode,'live','exec')
cmd=[sys.executable,'-B','-u','-c',episode,str(case),'libero_10_task_t9','10','A',str(gpu),'live',str(dev)]
def run():
    checked_profile()
    with (work/'episode.log').open('x') as log:
        outcome=subprocess.run(cmd,cwd=root,stdout=log,stderr=subprocess.STDOUT,timeout=7350)
    print('episode exited',outcome.returncode,flush=True)
    return outcome.returncode
os.chdir(root)
launch=(root/'launch.py').read_text()
front,sep,back=launch.partition("            with open('batch.log','a') as log:")
assert sep and "        finally:" in back and 'queue380.py' not in front
launch=front.replace('TemporaryDirectory(dir=Path.cwd())','TemporaryDirectory(dir=work)')+"            sys.exit(run())\n        finally:"+back.split("        finally:",1)[1]
assert 'queue380' not in launch
# Retry the same verified connection, then the selected experiment route if needed.
launch=launch.replace('valid=[43]',"valid=list(dict.fromkeys([43,sel['route_ordinal']]))")
launch=launch.replace("valid.sort(key=lambda i:ok[str(i)]['tls_s'])","assert all(i in ok or str(i) in ok for i in valid)")
launch=launch.replace("status=connect.curl(port)",'''status=connect.curl(port)
            if not connect.passed_response(status):
                time.sleep(1.5)
                status=connect.curl(port)
            print('endpoint status',status['http_status'],'transport code',status['curl_exit'],flush=True)''')
exec(compile(launch,'existing_job_route','exec'),dict(__name__='__main__',run=run,work=work,time=time))
