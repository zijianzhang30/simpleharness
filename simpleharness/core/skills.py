"""Load one frozen task skill into an episode's prompt and Cell worker."""

import ast
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

from simpleharness._paths import ROOT


SECTIONS = ('Procedure', 'Physical Knowledge', 'Recovery')
MODE_SECTIONS = {
    'none': (),
    'procedure': SECTIONS[:1],
    'physical': SECTIONS[:2],
    'recovery': SECTIONS,
    'executable': SECTIONS,
    'physical_only': ('Physical Knowledge',),
    'recovery_only': ('Recovery',),
    'helpers_only': (),
}
MODES = tuple(MODE_SECTIONS)
VARIANTS = ('static', 'astra')
NO_SKILL = 'No saved task skills. Use only capabilities reported by the current platform.'


def digest(text):
    return sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class TaskSkill:
    task: str
    mode: str
    metadata: dict
    sections: tuple[str, ...]
    markdown: str
    helpers: str
    functions: tuple[tuple[str, str, str], ...]

    def prompt(self, base):
        if base.count(NO_SKILL) != 1:
            raise ValueError('Expected one task skill instruction in the R5 prompt')
        guide = ('A task skill from earlier episodes is provided below. Derive targets from '
                 'current measurements. Follow the current task instruction and supported API.')
        parts = [base.replace(NO_SKILL, guide), '## Task Skill', *self.sections]
        if self.functions:
            definitions = '\n'.join(f'- `skill.{name}({args})` — {doc}'
                                    for name, args, doc in self.functions)
            parts.extend(['### Python Helpers', definitions])
        return '\n\n'.join(parts)

    def worker_program(self, program):
        if not self.functions:
            return program
        head, marker, body = program.partition('for line in sys.stdin:\n')
        if not marker:
            raise ValueError('Cell worker has no startup injection point')
        names = tuple(name for name, _, _ in self.functions)
        install = ("_skill_globals = dict(np=np, math=math)\n"
                   f"exec(compile({self.helpers!r}, '<skill_helpers>', 'exec'), _skill_globals)\n"
                   f"env['skill'] = SimpleNamespace(**{{name: _skill_globals[name] for name in {names!r}}})\n")
        return head + install + marker + body

    def receipt(self):
        return dict(task=self.task, skill=True, mode=self.mode, version=self.metadata['version'],
                    markdown_sha256=digest(self.markdown),
                    helpers_sha256=digest(self.helpers) if self.functions else None)


def load_skill(task, mode, root=ROOT / 'skills'):
    if mode not in MODES:
        raise ValueError(f'Unknown task skill mode {mode!r}')
    if mode == 'none':
        return None
    matches = []
    for path in root.glob('*/metadata.json'):
        metadata = json.loads(path.read_text())
        if metadata.get('task') == task:
            matches.append((path.parent, metadata))
    if len(matches) != 1:
        raise ValueError(f'Expected one frozen skill for {task}, found {len(matches)}')
    directory, metadata = matches[0]
    markdown = (directory / 'SKILL.md').read_text(encoding='utf-8')
    headings = list(re.finditer(r'^## ([^\n]+)$', markdown, re.MULTILINE))
    if tuple(heading[1] for heading in headings) != SECTIONS:
        raise ValueError(f'Invalid skill sections for {task}')
    ends = [heading.start() for heading in headings[1:]] + [len(markdown)]
    sections = tuple(markdown[heading.start():end].strip() for heading, end in zip(headings, ends))
    if any('\n' not in section for section in sections):
        raise ValueError(f'Empty skill section for {task}')
    helper_file = directory / 'helpers.py'
    helpers = ''
    functions = []
    if mode in ('executable', 'helpers_only') and helper_file.is_file():
        helpers = helper_file.read_text(encoding='utf-8')
        for node in ast.parse(helpers).body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue
            if (not isinstance(node, ast.FunctionDef) or node.decorator_list or node.name.startswith('_')
                    or not ast.get_docstring(node)):
                raise ValueError(f'Expected documented, undecorated functions in {helper_file}')
            functions.append((node.name, ast.unparse(node.args), ast.get_docstring(node)))
        if len({name for name, _, _ in functions}) != len(functions):
            raise ValueError(f'Duplicate helper names in {helper_file}')
    if mode == 'helpers_only' and not functions:
        raise ValueError(f'No Python helpers for {task}')
    by_heading = dict(zip(SECTIONS, sections))
    selected = tuple(by_heading[name] for name in MODE_SECTIONS[mode])
    return TaskSkill(task, mode, metadata, selected, markdown, helpers, tuple(functions))


def load_variant(task, mode, variant='static'):
    """Keep the original A–H modes separate from the full pooled bundle."""
    if variant == 'static':
        return load_skill(task, mode)
    if variant != 'astra' or mode != 'executable':
        raise ValueError('The Astra bundle requires SH_SKILL_MODE=executable')
    skill = load_skill(task, mode, root=ROOT / 'skills' / 'astra')
    receipt = skill.receipt()
    for field in ('markdown_sha256', 'helpers_sha256'):
        if not receipt[field] or receipt[field] != skill.metadata[field]:
            raise ValueError(f'Frozen {task} Skill differs from its manifest ({field})')
    return skill
