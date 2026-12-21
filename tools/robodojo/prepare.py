"""Select the actual file ID in a private, sparse evaluation tree."""
from pathlib import Path
import shutil

base = Path.cwd()
p = base/'bench/env/seed_manager/seed_manager.py'
code = p.read_text()
if 'SH_LAYOUT' not in code:
    a = code.index('        matching_files = [str(p)')
    b = code.index('        excluded =', a)
    code = code[:a]+'''        idx = int(os.environ['SH_LAYOUT'])
        path = layout_dir / f"{self.task_name}_{idx}.json"
        if path not in matching_files:
            raise FileNotFoundError(path)
        self.seed_info = {idx: {"scene_layout": str(path)}}
        all_layout_ids = [idx]
'''+code[b:]
    p.write_text(code)
policy = base/'bench/XPolicyLab/policy/SimpleHarness'
for name in ('model.py', 'deploy.yml'):
    shutil.copyfile(Path(__file__).with_name(name), policy/name)
