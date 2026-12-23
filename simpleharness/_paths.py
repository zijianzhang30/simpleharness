"""Resolve bundled Cell sources relative to the installed package, never the launch directory."""
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
R5_DIR = PACKAGE / 'adapters' / 'llm4robot'


def cell_source_path(name):
    # The isolated interpreter uses the original flat names, without importing this package.
    if name in ('geometry', 'heightmap'):
        return PACKAGE / 'perception' / f'{name}.py'
    if name.startswith('r5_') and name.isidentifier():
        return R5_DIR / f'{name}.py'
    raise ValueError(f'Unknown Cell module {name}')
