from research._paths import resolve as _ccv2_path
"""Prepared epoch entry point. Not invoked by Stage8L readiness checks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
HERE = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['gru', 'transformer', 'missingness'], required=True)
    p.add_argument('--seed', type=int, choices=[1729, 2718, 31415], required=True)
    p.add_argument('--device', choices=['cpu', 'cuda:0'], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--resume', type=Path)
    args = p.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    from ingest import Inventory
    from training import Trainer, Config, StepBudget
    from model import HierarchicalTemporalTransformer
    from adapters import RecordingGRU
    cfg = json.loads((HERE / 'RUN_CONFIG.json').read_text())
    output = args.output
    if output.resolve() != output or not output.is_relative_to(HERE / 'runs'):
        raise PermissionError('Use a fresh absolute output under the new Stage8L runs directory')
    if output.exists():
        raise FileExistsError(output)
    inventory = Inventory()
    train = inventory.load('train')
    validation = inventory.load('validation')
    config = Config(seed=args.seed, selection_seed=1729, windows=4, batch_size=8, learning_rate=0.001, weight_decay=0.0001, gradient_clip=1.0, max_epochs=100, patience=15, min_delta=0.0001, device=args.device, representation='missingness_only' if args.model == 'missingness' else 'primary')
    factory = RecordingGRU if args.model == 'gru' else HierarchicalTemporalTransformer
    trainer = Trainer(factory, train, validation, inventory.registry, config, StepBudget(cfg['max_optimizer_steps_per_run']))
    trainer.context['ingestion_and_policy'] = {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in ['ingest.py', 'POLICY.json', 'RUN_CONFIG.json', 'TRAINING_SOURCES.json', 'VALIDATION_SOURCES.json']}
    if args.resume:
        trainer.restore(args.resume)
    output.parent.mkdir(parents=True, exist_ok=True)
    trainer.run(output)
if __name__ == '__main__':
    main()
