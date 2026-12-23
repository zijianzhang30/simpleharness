"""Client side of the RoboDojo SimpleHarness evaluation."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess as sp
import sys
import time
from threading import Event

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'runs/llm4robot8-20261218'))
from client import planner
from simpleharness.core.worker import cell_source

MODEL='gpt-6-astra'
PROMPT=Path(__file__).with_name('prompt.txt').read_text()
HASH=hashlib.sha256(PROMPT.encode()).hexdigest()


def save(p,data):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(p)


def ssh(slot):
    h=json.loads(Path('hosts.local.json').read_text())[int(slot>=8)]
    return (['ssh','-o','BatchMode=yes','-o','ConnectTimeout=20','-o','ServerAliveInterval=20',
            '-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+h['known_hosts'],
            '-p',str(h['port']),h['host']],h['base']+'/runs/'+Path.cwd().name)


def validate(r,j,tag):
    v=r['verdict']
    if not (r['tag']==tag and all(r[k]==j[k] for k in ('task','layout','seed','layout_sha256'))
            and r['budget_s']==5400 and r['replies']==100 and r['skill'] is False and r['depth'] is False
            and type(r['turns']) is int and 0<r['turns']<=100
            and r['reason'] in ('finish','native_end','time_limit','reply_limit')
            and type(r['success']) is bool and 0<=r['score']<=1
            and v['layout']==j['layout'] and v['success'] is r['success']
            and all(type(v[k]) is int for k in ('step','step_limit'))
            and 0 < v['step_limit'] == r['step_limit'] and 0 <= v['step'] <= v['step_limit']
            and ('step' not in r or (type(r['step']) is int and r['step']==v['step']))):
        raise ValueError('Inconsistent RoboDojo receipt')


def run(job,slot,tag):
    smoke=tag.startswith('smoke')
    name=f"{job['task']}-{job['seed']}-{job['layout']}-{tag}"
    d=Path(name)
    d.mkdir()
    cli,remote=ssh(slot)
    cmd=f"cd {remote} && exec python -Bu ../../tools/robodojo/launch.py {slot%8} {job['task']} {job['seed']} {job['layout']} {tag}"
    save(d/'settings.json',dict(job,model=MODEL,effort='xhigh',skill=False,slot=slot,prompt_sha256=HASH,
                                smoke=smoke,started=time.time(),output_limit=32000))
    if not smoke:
        import tiktoken
        enc=tiktoken.get_encoding('o200k_base')
        p=planner(d,MODEL,PROMPT)
        p.effort='xhigh'
    result=None
    with (d/'ssh.log').open('wb') as err,(d/'turns.jsonl').open('x') as log:
        sim=sp.Popen(cli+[cmd],stdin=sp.PIPE,stdout=sp.PIPE,stderr=err)
        try:
            for line in sim.stdout:
                msg=json.loads(line)
                if 'result' in msg:
                    result=msg['result']
                    break
                if 'unstable' in msg:
                    assert not (d/'requested').exists() and msg['unstable']==job['layout']
                    save(d/'unstable.json',msg)
                    return
                packet=msg['packet']
                assert len(msg['images'])==3 and 1<=packet['turn']<=100
                print(time.ctime(),name,packet['turn'],packet['state']['step'],flush=True)
                tokens=0
                if smoke:
                    print(str(packet)[:1500],flush=True)
                    code="print(robo.observe().cam,robo.wait(1))" if packet['turn']==1 else 'FINISH'
                else:
                    images=[base64.b64decode(i) for i in msg['images']]
                    (d/'requested').touch()
                    try:
                        text=''.join(p((json.dumps(packet),images),Event(),time.monotonic()+packet['remaining_s']))
                        tokens=len(enc.encode_ordinary(text))
                        code=cell_source(text.strip()).strip() if tokens<=32000 else "print('Reply exceeds 32000 tokens')"
                    except TimeoutError:
                        continue
                print(json.dumps(dict(packet=packet,code=code,tokens=tokens)),file=log,flush=True)
                sim.stdin.write((json.dumps(dict(code=code))+'\n').encode())
                sim.stdin.flush()
        finally:
            if not smoke:p.close()
            sim.stdin.close()
            print('exit',sim.wait(timeout=150),flush=True)
    if result is None:
        result=json.loads(sp.check_output(cli+[f'cat {remote}/episodes/{name}/result.json'],timeout=40))
    print(result,flush=True)
    validate(result,job,tag)
    save(d/'result.json',result)


if __name__=='__main__':
    idx,slot,tag,*extra=sys.argv[1:]
    job=json.loads(Path('manifest.json').read_text())[int(idx)]
    if extra:
        assert int(extra[0])-job['layout'] in (0,20)
        job.update(layout=int(extra[0]),layout_sha256=extra[1])
    run(job,int(slot),tag)
