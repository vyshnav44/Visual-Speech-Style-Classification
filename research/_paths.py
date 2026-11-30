"""Configurable bindings for historical reference modules; no private defaults."""
from pathlib import Path
import os
import sys
ROOT=Path(__file__).resolve().parent

def resolve(kind,name):
    if kind=='research':return str(ROOT/name)
    executable=Path(name).name
    if kind=='tool' or (name.startswith('envs/') and '/bin/' in name):
        if executable.startswith('python'):
            return os.environ.get('CCV2_EXTRACT_PYTHON' if name.startswith('envs/') else 'CCV2_TRAIN_PYTHON',sys.executable)
        return os.environ.get('CCV2_'+executable.upper().replace('.','_'),executable)
    root=os.environ.get('CCV2_DATA_ROOT')
    if not root:raise RuntimeError('Set CCV2_DATA_ROOT to an authorized local research-data root')
    return str(Path(root)/name)
