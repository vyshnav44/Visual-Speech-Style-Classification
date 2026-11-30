from research._paths import resolve as _ccv2_path
"""Exactly one registered seed-1729 multilingual Transformer campaign."""
import argparse
import os
from pathlib import Path
import json
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('NVIDIA_TF32_OVERRIDE', '0')
from controller import HERE, ROOT, Config, StepBudget, HierarchicalTemporalTransformer, run, preservation, write_json, sha
from pooled_training import PooledTrainer
from pooled_data import PooledInventory, epoch_indices
import torch

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if not args.output.is_absolute() or not args.output.resolve().is_relative_to(HERE / 'runs') or args.output.exists():
        raise PermissionError('Fresh absolute Stage8O/runs output required')
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('Existing Slurm GPU allocation required')
    started = time.monotonic()
    preservation()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    inventory = PooledInventory()
    train = inventory.load('train')
    validation = inventory.load('validation')
    trainer = PooledTrainer(HierarchicalTemporalTransformer, train, validation, inventory.ownership, Config(seed=1729, device='cuda:0'), StepBudget(2000))
    reference = json.loads((ROOT / 'stage8n_pooled_training_v1/runs/transformer_seed1729_epoch1_13743/RESULTS.json').read_text())
    if trainer.context != reference['context']:
        raise ValueError('Historical source/data/normalizer/initialization context mismatch')
    if len(train) != 160 or len(trainer.normalizer.fit_recordings) != 149 or len(trainer.normalizer.fit_subjects) != 79 or (len(epoch_indices(train, inventory.ownership, 0)) != 156):
        raise ValueError('Frozen pooled inventory changed')
    context = dict(study='exploratory', seed=1729, config=trainer.context['config'], initialization='fresh registered seed; historical epoch 13743 preserved, not resumed', max_epochs=100, max_optimizer_calls=2000, checkpoint_selection='Portuguese validation log loss', controller_sources={p.name: sha(p) for p in sorted(HERE.glob('*.py'))}, preservation_manifest=sha(HERE / 'PRESERVATION.json'), registered_run_config=sha(HERE / 'RUN_CONFIG.json'), job_id=os.environ['SLURM_JOB_ID'], gpu=torch.cuda.get_device_name(0))
    run(trainer, args.output, context, verify_historical_first=True)
    write_json(args.output / 'EXECUTION.json', dict(total_process_seconds=time.monotonic() - started, payload_loads=inventory.loads, fitting_recordings=149, fitting_subjects=79, job_id=os.environ['SLURM_JOB_ID'], gpu=torch.cuda.get_device_name(0), peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(), peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(), actual_optimizer_calls=trainer.budget.used, epochs=trainer.epoch))
if __name__ == '__main__':
    main()
