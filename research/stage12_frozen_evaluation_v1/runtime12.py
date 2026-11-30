from research._paths import resolve as _ccv2_path
"""Load the exact bound Stage11 scientific implementation without executing entrypoints."""
import importlib.util, sys
from contracts12 import STAGE

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m

def stage11():
    common = module('common', STAGE / 'common.py')
    motion = module('motion', STAGE / 'motion.py')
    dataset = module('_stage12_bound_dataset', STAGE / 'dataset.py')
    return (common, motion, dataset)
