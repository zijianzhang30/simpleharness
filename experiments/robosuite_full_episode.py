"""Run or preflight a frozen BiForge / HexaShell arm-specific native episode."""
import argparse,hashlib,io,json,os,sys
from pathlib import Path
from threading import Event
from PIL import Image

lab=Path(os.environ.get('SIMPLEHARNESS_LAB',Path.cwd().parent/'libero-cross-task-scaling-20261204')).resolve()
tasks={'TwoArmLift':'Use both arms to lift the pot by its two handles above the table.',
       'TwoArmHandover':'Pick up the hammer with the left arm and transfer it to the right arm so its handle is held above the table.',
       'TwoArmPegInHole':'Insert the peg mounted on one wrist into the hole in the plate on the other wrist.',
       'TwoArmTransport':'Move the payload into the target bin and the trash into the trash bin.',
       'Lift':'Lift the cube above the table.','Stack':'Stack the red cube on the green cube.',
       'NutAssembly':'Place the square nut and round nut onto their corresponding pegs.',
       'PickPlace':'Put each grocery item into its corresponding destination compartment.',
       'Door':'Open the door.','Wipe':'Wipe the marked areas off the table surface.',
       'ToolHang':'Assemble the stand and hang the tool on the frame.'}

def dump(file,val):
    tmp=file.with_suffix('.tmp')
    tmp.write_text(json.dumps(val,indent=2))
    tmp.replace(file)

def image_bytes(x):
    f=io.BytesIO();Image.fromarray(x).save(f,format='PNG');return f.getvalue()

def source_digest(src, entry):
    """Hash the deployable source including the driver, before any evaluation."""
    files = {str(f.relative_to(src)):f for f in src.rglob('*')
             if f.is_file() and '__pycache__' not in f.parts and f.suffix not in ('.pyc','.pyo')
             and f.name != 'release.json'}
    files['entry.py'] = Path(entry)
    digest = hashlib.sha256()
    for name, path in sorted(files.items(), key=lambda item: Path(item[0])):
        digest.update(name.encode()+b'\0'+path.read_bytes())
    return digest.hexdigest()


def method_info(src, method, dual, result):
    if method != 'biforge':
        return dict(features='hexashell_native')
    manifest = src/'base-manifest.json'
    base = json.loads(manifest.read_text()).get('biforge_base') if manifest.is_file() else None
    info = {key: result[key] for key in ('backend','harness_version','motion','capabilities',
            'core_sha256','adapter_sha256','guide_sha256','worker_sha256','skill','depth')}
    if info['skill'] or info['depth'] != (not dual) or info['capabilities']['depth'] != info['depth']:
        raise ValueError('Unexpected BiForge sensor or Skill configuration')
    return dict(info, biforge_base=base, features='full_no_skill' if dual else 'single_arm_no_skill')


def execute(root,task,seed,method,out,check,sam3=None):
    src=Path(os.environ.get('ROBOSUITE_METHOD_SOURCE',root/'method-base'))
    release=json.loads((src/'release.json').read_text()) if (src/'release.json').is_file() else None
    if not check and not release:raise RuntimeError('No frozen formal release.')
    fingerprint=source_digest(src, __file__)
    if release and release['sha256']!=fingerprint:
        raise ValueError('Frozen entry point or method source changed')
    sys.path.insert(0,str(lab))
    import baseline
    sys.path[:0]=[str(src),*[str(p) for p in baseline.PYPATH]]
    from simpleharness.adapters.robosuite.native_full import PandaWorld, DUAL
    if release and (release['method'] != method or release['embodiment'] != ('dual' if task in DUAL else 'single')):
        raise ValueError('Frozen method or embodiment does not match the request')
    from simpleharness.core.codex_stream import CodexPlanner
    from simpleharness.core.worker import cell_source
    import local_worker
    out.mkdir(exist_ok=False,parents=True)
    world=PandaWorld(task,seed,root/'layouts'/f'{task}-s{seed}',out)
    planner=None
    validated=[]
    def record(row):
        with (out/'cells.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
    def respond(packet,frames,deadline):
        nonlocal planner
        pictures=[image_bytes(x) for x in (frames.values() if isinstance(frames,dict) else frames)]
        if not pictures: raise RuntimeError('Empty RGB observation')
        if check:
            if world.dual:
                script="""s=robo.state()
assert len(s['left']['q'])==7 and len(s['right']['q'])==7
assert callable(robo.carry) and callable(robo.matches)
p=robo.pair()
lr=[]
for name in ('left','right'):
    a=s[name]
    lr.append((np.array(a['xyz'])+np.array([0,0,.03]),a['quat_wxyz']))
print(robo.matches([lr[0]],[lr[1]]))
r=robo.dual(lr[0],lr[1])
print('full-motion-checked',r.steps_used)
"""
            else:
                script="""s=robo.state()['arm']; print(robo.locate('agentview',(128,128))); r=robo.move('arm',np.array(s['xyz'])+[0,0,.03]); print('single-motion-checked',r.steps_used)"""
            if packet['turn']==1:return script
            validated.append(packet['output'])
            return 'FINISH'
        if planner is None:
            from simpleharness.adapters.robosuite.policy import profile as checked_profile
            profile=checked_profile(lab)
            directory=out/'workspace';directory.mkdir(exist_ok=True)
            planner=CodexPlanner('Produce one executable Python Cell using the supplied robo API, or FINISH.',directory,
                                 'gpt-6-astra',dict(os.environ,CODEX_HOME=str(profile)),binary=str(lab/'bin/codex'),effort='high',fast=True)
        result=''.join(planner((json.dumps(packet),pictures),Event(),deadline)).strip()
        if not result or planner.service_tier!='priority': raise RuntimeError('Missing model reply or priority service confirmation')
        dump(out/'model-service.json',{'model':planner.model,'effort':planner.effort,'service_tier':planner.service_tier})
        with (out/'replies.jsonl').open('a') as f: f.write(json.dumps(dict(turn=packet['turn'],code=result))+'\n')
        return cell_source(result.partition('\n')[2][:-3].strip() if result.startswith('```') and result.endswith('```') else result)
    try:
        if method=='biforge':
            if world.dual:
                from simpleharness.adapters.robosuite.biforge_full import run
            else:
                from simpleharness.adapters.robosuite.biforge_single import run
            result=run(world,tasks[task],respond,record,local_worker.spawn)
            if check and (not validated or '-motion-checked' not in validated[0] or world.step<=0 or 'Traceback' in validated[0]):
                raise RuntimeError('BiForge preflight: '+str(validated)[:1200])
        else:
            from simpleharness.adapters.robosuite.hexa_full import run
            result=run(world,tasks[task],check,sam3,lab)
        if world.success!=bool(world.native._check_success()) or not 0<=world.step<=1000:
            raise RuntimeError('Invalid native result')
        model=None if check else json.loads((out/'model-service.json').read_text())
        if not check and model.get('service_tier')!='priority':raise RuntimeError('Unconfirmed Fast service')
        dump(out/'receipt.json',dict(**world.initial,method=method,check=check,success=world.success,step=world.step,
              turns=result['turns'],reason=result['reason'],model_service=model,sensors='RGB' if world.dual else 'RGB-D',
              source_sha256=fingerprint, release_sha256=release['sha256'] if release else None, **method_info(src,method,world.dual,result)))
    finally:
        if planner: planner.close()
        world.close()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path);p.add_argument('task',choices=tasks);p.add_argument('seed',type=int)
    p.add_argument('method',choices=['biforge','hexashell']);p.add_argument('output',type=Path)
    p.add_argument('--check',action='store_true');p.add_argument('--sam3')
    args=p.parse_args();execute(args.root.resolve(),args.task,args.seed,args.method,args.output,args.check,args.sam3)
