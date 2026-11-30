from research._paths import resolve as _ccv2_path
"""Prepared CPU/GPU arm runner. No execution without the explicit --execute flag."""
import argparse
import os
from pathlib import Path
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('NVIDIA_TF32_OVERRIDE', '0')
from bindings import HERE, StepBudget, load_development, torch, verify_preparation, write_json
from trainer import MatchedTrainer
from run import run, validate_output

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=['A', 'B'], required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda:0'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        parser.error('Training requires explicit --execute; use check.py for preparation only')
    validate_output(args.output, args.arm)
    verify_preparation()
    if args.device.startswith('cuda'):
        if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
            raise RuntimeError('Existing Slurm GPU allocation required')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    (train, validation, ownership, loads) = load_development()
    trainer = MatchedTrainer(train, validation, ownership, args.arm, args.device, StepBudget(2000))
    run(trainer, args.output)
    write_json(args.output / 'EXECUTION.json', dict(arm=args.arm, device=args.device, total_process_seconds=time.monotonic() - started, payload_loads=loads, job_id=os.environ.get('SLURM_JOB_ID'), gpu=torch.cuda.get_device_name(0) if args.device.startswith('cuda') else None, peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if args.device.startswith('cuda') else None, peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved() if args.device.startswith('cuda') else None, optimizer_calls=trainer.budget.used, epochs=trainer.epoch))
if __name__ == '__main__':
    main()
