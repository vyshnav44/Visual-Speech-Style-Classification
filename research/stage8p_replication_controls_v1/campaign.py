from research._paths import resolve as _ccv2_path
"""One serial Slurm campaign; exclusive claims, fresh states, no retry paths."""
import gc
import json
import os
from pathlib import Path
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('NVIDIA_TF32_OVERRIDE', '0')
from controller import HERE, ROOT, preservation, write_json, sha, run, Config, StepBudget
from trainers import FeatureTrainer, MaskOnlyTransformer, masks_only, duration_metadata, DurationTrainer
from pooled_data import PooledInventory
from shared import HierarchicalTemporalTransformer, RecordingGRU
import torch

def one_experiment(model_name, seed, baseline, job_id):
    name = f'{model_name}_seed{seed}'
    write_json(HERE / 'claims' / f'{name}.json', dict(job_id=job_id, model=model_name, seed=seed))
    output = HERE / 'runs' / name
    if output.exists():
        raise FileExistsError(output)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    if model_name == 'duration':
        (train, validation) = duration_metadata()
        trainer = DurationTrainer(train, validation, seed, 'cuda:0')
        loads = ['registered_training_duration_metadata', 'registered_Portuguese_validation_duration_metadata']
        assert all((not hasattr(r, 'values') and (not hasattr(r, 'validity')) and (not hasattr(r, 'support')) for r in train + validation))
        if trainer.context['train'] != baseline['duration_train'] or trainer.context['validation'] != baseline['duration_validation']:
            raise ValueError('Duration metadata changed')
        parameters = 2
    else:
        inventory = PooledInventory()
        (train, validation) = (inventory.load('train'), inventory.load('validation'))
        ownership = inventory.ownership
        loads = inventory.loads[:]
        if model_name == 'missingness':
            (train, validation) = (masks_only(train), masks_only(validation))
            del inventory
            gc.collect()
        factory = {'transformer': HierarchicalTemporalTransformer, 'gru': RecordingGRU, 'missingness': MaskOnlyTransformer}[model_name]
        trainer = FeatureTrainer(factory, train, validation, ownership, Config(seed=seed, device='cuda:0', representation='missingness_only' if model_name == 'missingness' else 'primary'), StepBudget(2000))
        if trainer.context['train'] != baseline['mask_train' if model_name == 'missingness' else 'train'] or trainer.context['validation'] != baseline['mask_validation' if model_name == 'missingness' else 'validation']:
            raise ValueError('Frozen source tensors changed')
        if len(trainer.normalizer.fit_recordings) != 149 or len(trainer.normalizer.fit_subjects) != 79:
            raise ValueError('Fitting inventory changed')
        if model_name != 'missingness':
            if trainer.normalizer.dumps() != baseline['normalizer']:
                raise ValueError('Pooled normalizer changed')
        elif trainer.normalizer.mean != (0.0,) * 9 or trainer.normalizer.scale != (1.0,) * 9:
            raise ValueError('Mask projection retained measurement values')
        parameters = 5121 if model_name == 'gru' else 102017
    if sum((p.numel() for p in trainer.model.parameters())) != parameters:
        raise ValueError('Architecture parameter count changed')
    context = dict(model=model_name, seed=seed, parameters=parameters, study='exploratory frozen Indonesian-pilot/Portuguese validation only', max_epochs=100, max_optimizer_calls=2000, config=__import__('dataclasses').asdict(trainer.config), checkpoint_selection='Portuguese validation log loss', controller_sources={p.name: sha(p) for p in sorted(HERE.glob('*.py'))}, registered_config_sha256=sha(HERE / 'RUN_CONFIG.json'), sampler_sha256=sha(HERE / 'SAMPLER_SCHEDULE.json'), job_id=job_id, gpu=torch.cuda.get_device_name(0), input_contract='scalar duration + eligibility only' if model_name == 'duration' else 'value-free masks/support only; nonzero values rejected' if model_name == 'missingness' else 'registered 19 channels')
    result = run(trainer, output, context)
    torch.cuda.synchronize()
    execution = dict(job_id=job_id, model=model_name, seed=seed, parameters=parameters, total_process_seconds=time.monotonic() - started, payload_loads=loads, epochs=trainer.epoch, optimizer_calls=trainer.budget.used, peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(), peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(), indonesian_heldouts_loaded=False, portuguese_test_loaded=False)
    write_json(output / 'EXECUTION.json', execution)
    return dict(model=model_name, seed=seed, epochs=result['epochs'], best_epoch=result['best_epoch'], updates=result['updates'], best_validation_loss=result['best_validation_loss'])

def main():
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise RuntimeError('Existing Slurm GPU allocation required')
    preservation()
    for (name, digest) in json.loads((HERE / 'IMPLEMENTATION_SHA256.json').read_text()).items():
        if sha(HERE / name) != digest:
            raise ValueError('Campaign implementation changed')
    job_id = os.environ['SLURM_JOB_ID']
    write_json(HERE / 'CAMPAIGN_CLAIM.json', dict(job_id=job_id, max_runs=11, automatic_retries=0))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    baseline = json.loads((HERE / 'BASELINE.json').read_text())
    experiments = json.loads((HERE / 'RUN_CONFIG.json').read_text())['experiments']
    assert len(experiments) == len({(r['model'], r['seed']) for r in experiments}) == 11
    assert not any((r == dict(model='transformer', seed=1729) for r in experiments))
    completed = []
    started = time.monotonic()
    for experiment in experiments:
        print('START', json.dumps(experiment), flush=True)
        completed.append(one_experiment(experiment['model'], experiment['seed'], baseline, job_id))
        print('COMPLETE', json.dumps(completed[-1]), flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    write_json(HERE / 'CAMPAIGN_RESULT.json', dict(status='PASS', job_id=job_id, completed=completed, total_seconds=time.monotonic() - started, research_runs=11, automatic_retries=0, preserved_bindings=preservation()))
if __name__ == '__main__':
    main()
