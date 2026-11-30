from research._paths import resolve as _ccv2_path
"""Frozen inference only. No optimizer, checkpoint selection or normalization fitting."""
import argparse, copy, math, sys
from collections import Counter
from contracts12 import *
from metrics12 import evaluate, summarize, paired, uncertainty, METRICS
from runtime12 import stage11, module
from extract12 import eval_sources, extraction_hash, verify_artifact

def checkpoint(cp):
    import torch
    for (name, entry) in load(HERE / 'FROZEN_CHECKPOINT_MANIFEST.json')['normalizers'].items():
        require(sha(HERE / entry['frozen_path']) == entry['sha256'] and sha(STAGE / name) == entry['sha256'], 'Frozen normalization changed')
    model_module = module('_stage12_bound_model', STAGE / 'model.py')
    model = model_module.make_model(cp['seed'], cp['arm'] == 'enhanced')
    state = torch.load(HERE / cp['frozen_path'], map_location='cpu', weights_only=True)
    require(state['context']['arm'] == cp['arm'] and state['context']['seed'] == cp['seed'] and (state['best_epoch'] == cp['selected_epoch']), 'Checkpoint context')
    model.load_state_dict(state['model'], strict=True)
    model.eval()
    model.requires_grad_(False)
    require(sum((p.numel() for p in model.parameters())) == cp['parameters'] and tuple(model.projection.weight.shape) == (64, cp['channels']), 'Input channels/parameters')
    require(all((torch.isfinite(p).all() for p in model.parameters())), 'Finite frozen parameters')
    result = load(STAGE / 'runs' / f"{cp['arm']}_seed{cp['seed']}" / 'RESULTS.json')
    require(state['best_predictions'] == result['predictions'], 'Saved checkpoint prediction provenance')
    return model

def predict(model, rr, artifacts, enhanced, dataset):
    import torch
    out = []
    norm = load(HERE / 'frozen/motion_normalizer.json')
    with torch.inference_mode():
        for start in range(0, len(rr), 8):
            chunk = rr[start:start + 8]
            (x, _) = dataset.batch(chunk, artifacts, norm, enhanced)
            require(x.shape[-1] == (51 if enhanced else 19), 'Model input channel contract')
            if enhanced:
                (base, _) = dataset.batch(chunk, artifacts, norm, False)
                require(torch.equal(x[..., :19], base), 'Exact original prefix')
            (logits, skip) = model(x.to(next(model.parameters()).device))
            prob = logits.sigmoid().cpu().tolist()
            for (r, p, abstain) in zip(chunk, prob, skip.cpu().tolist()):
                require(bool(abstain) == (not bool(r['selected'])), 'Original eligibility/abstention preservation')
                out.append(dict(subject=r['subject'], recording=r['recording'], language=r['language'], label=r['label'], probability=None if abstain else p))
    return out

def validation_inference():
    import torch
    compute()
    sources()
    implementation()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    require(torch.cuda.is_available(), 'Stage11-matched CUDA inference required')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    (c, m, d) = stage11()
    rr = sorted([r for r in d.load_original()['records'] if r['split'] == 'validation'], key=lambda r: (r['language'], r['recording']))
    art = d.motion_artifacts(rr)
    records = []
    checks = []
    for cp in sources()['checkpoints']:
        model = checkpoint(cp).to('cuda:0')
        out = predict(model, rr, art, cp['arm'] == 'enhanced', d)
        saved = {r['recording']: r for r in load(STAGE / 'runs' / f"{cp['arm']}_seed{cp['seed']}" / 'RESULTS.json')['predictions']}
        delta = 0.0
        for r in out:
            s = saved[r['recording']]
            require((r['subject'], r['label']) == (s['subject'], s['label']), 'Inference label alignment')
            if r['probability'] is not None:
                delta = max(delta, abs(r['probability'] - s['probability']))
                require((r['probability'] >= 0.5) == (s['probability'] >= 0.5), 'Decision reproduction')
            records.append(dict(seed=cp['seed'], arm=cp['arm'], **r, saved_probability=s['probability'], absolute_difference=abs(r['probability'] - s['probability']) if r['probability'] is not None else None))
        print('VALIDATION_BACKEND_DIFFERENCE', cp['arm'], cp['seed'], delta, flush=True)
        checks.append(dict(seed=cp['seed'], arm=cp['arm'], strict_load=True, input_channels=cp['channels'], parameters=cp['parameters'], max_absolute_probability_difference=delta, metrics=evaluate(out)))
    eligible = [r for r in rr if r['selected']]
    changed = copy.deepcopy(eligible)
    changed_art = {}
    for (i, r) in enumerate(changed):
        a = copy.deepcopy(art[r['recording']])
        r['label'] = 1 - r['label']
        r['subject'] = 'arbitrary_identity'
        r['language'] = 'arbitrary_language'
        r['recording'] = f'/arbitrary/path/renamed_{i}.mp4'
        changed_art[r['recording']] = a
    for enhanced in (False, True):
        (x, y) = d.batch(eligible, art, load(HERE / 'frozen/motion_normalizer.json'), enhanced)
        (xx, yy) = d.batch(changed, changed_art, load(HERE / 'frozen/motion_normalizer.json'), enhanced)
        require(torch.equal(x, xx) and torch.equal(y, 1 - yy), 'Metadata/label input noninterference')
    csvsave(HERE / 'VALIDATION_FROZEN_INFERENCE.csv', records)
    save(HERE / 'pilot/NUMERICAL_BACKEND_DIAGNOSTIC.json', dict(checkpoints=checks, maximum_absolute_probability_difference=max((c['max_absolute_probability_difference'] for c in checks)), all_decisions_identical=True, device='cuda:0', gpu=torch.cuda.get_device_name(0), tf32=False))
    require(max((c['max_absolute_probability_difference'] for c in checks)) < 2e-06, 'Stage11-matched GPU probability agreement (absolute tolerance 2e-6)')
    save(HERE / 'pilot/VALIDATION_INFERENCE_VERIFICATION.json', dict(status='PASS', checkpoints=checks, metadata_label_noninterference=True, training_performed=False, evaluation_cohort_inference=False))
    p = load(HERE / 'pilot/EXTRACTION_VERIFICATION.json')
    require(p['status'] == 'PASS' and p['extraction_sha256'] == extraction_hash(), 'Extraction pilot')
    save(HERE / 'pilot/PILOT_VERIFICATION.json', dict(status='PASS', extraction_sha256=extraction_hash(), native_extraction=p, validation_inference='PASS', real_training_steps=0, evaluation_cohort_predictions=0))
    print('Two-window extraction and all-six validation frozen inference PASS')
    from report12 import main as refresh_reports
    refresh_reports()

def finalizer():
    compute()
    eval_sources()
    implementation()
    reg = load(HERE / 'REGISTRATION.json')['records']
    base = {r['recording']: r for r in load(HERE / 'evaluation_original_records.json.gz')['records']}
    counts = Counter()
    featurehash = {}
    quality = []
    (c, m, d) = stage11()
    for r in reg:
        if not r['eligible']:
            continue
        name = Path(r['recording']).stem
        p = HERE / 'features' / (name + '.json.gz')
        marker = load(HERE / 'features' / (name + '.COMPLETE.json'))
        require(marker['artifact_sha256'] == sha(p) and marker['extraction_sha256'] == extraction_hash() and (marker['registration_sha256'] == sha(HERE / 'REGISTRATION.json')), 'Finalization marker binding')
        a = load(p)
        frames = verify_artifact(r, a)
        featurehash[str(p)] = sha(p)
        featurehash[str(HERE / 'features' / (name + '.COMPLETE.json'))] = sha(HERE / 'features' / (name + '.COMPLETE.json'))
        counts[r['language']] += 1
        rr = base[r['recording']]
        require(all((not mask or rr['support'][i][b] for (i, w) in enumerate(a['windows']) for (b, mm) in enumerate(w['validity']) for mask in mm)), 'Motion outside original support')
        for (j, f) in enumerate(c.NEW_FEATURES):
            quality.append(dict(language=r['language'], recording=r['recording'], subject=r['subject'], label=r['label'], feature=f, valid_bins=sum((w['validity'][b][j] for w in a['windows'] for b in range(25))), total_bins=100, native_observations=frames))
    require(dict(counts) == {'portuguese': 18, 'hindi': 93}, 'Full cohort extraction required; no silent exclusions')
    csvsave(HERE / 'EVALUATION_FEATURE_QUALITY.csv', quality)
    save(HERE / 'EXTRACTION_VERIFICATION.json', dict(status='PASS', eligible_by_language=dict(counts), features=featurehash, extraction_sha256=extraction_hash(), registration_sha256=sha(HERE / 'REGISTRATION.json'), cohort_restrictions=False, normalizer_refit=False))
    print('All 111 eligible recordings verified; inference gate PASS')

def execute():
    import torch
    compute()
    eval_sources()
    implementation()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    require(torch.cuda.is_available(), 'Stage11-matched CUDA inference required')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gate = load(HERE / 'EXTRACTION_VERIFICATION.json')
    require(gate['status'] == 'PASS' and gate['extraction_sha256'] == extraction_hash() and (gate['registration_sha256'] == sha(HERE / 'REGISTRATION.json')), 'Full extraction gate')
    for (p, h) in gate['features'].items():
        require(sha(p) == h, 'Finalized feature changed')
    (c, m, d) = stage11()
    rr = load(HERE / 'evaluation_original_records.json.gz')['records']
    art = {r['recording']: load(HERE / 'features' / (Path(r['recording']).stem + '.json.gz')) for r in rr if r['selected']}
    resultdir = HERE / 'results'
    resultdir.mkdir(exist_ok=True)
    for cp in sources()['checkpoints']:
        p = resultdir / f"{cp['arm']}_seed{cp['seed']}.json"
        marker = p.with_suffix('.COMPLETE.json')
        if marker.exists():
            mm = load(marker)
            require(mm['sha256'] == sha(p) and mm['checkpoint_sha256'] == cp['sha256'] and (mm['extraction_gate_sha256'] == sha(HERE / 'EXTRACTION_VERIFICATION.json')), 'Completed inference binding')
            continue
        require(not p.exists(), 'Unmarked inference output requires review')
        model = checkpoint(cp).to('cuda:0')
        predictions = predict(model, sorted(rr, key=lambda r: (r['language'], r['recording'])), art, cp['arm'] == 'enhanced', d)
        save(p, dict(seed=cp['seed'], arm=cp['arm'], predictions=predictions, checkpoint_sha256=cp['sha256'], normalizers='frozen training-only', threshold=0.5))
        save(marker, dict(sha256=sha(p), checkpoint_sha256=cp['sha256'], extraction_gate_sha256=sha(HERE / 'EXTRACTION_VERIFICATION.json')))
    reporting()

def reporting():
    allpred = []
    metrics = []
    summaries = []
    differences = []
    cis = []
    for (lang, drawpath) in [('portuguese', ROOT / 'stage8q_portuguese_test_v1/BOOTSTRAP_DRAWS.json'), ('hindi', ROOT / 'stage8v_hindi_zero_shot_v1/BOOTSTRAP_DRAWS.json')]:
        by = {}
        for cp in sources()['checkpoints']:
            result = load(HERE / 'results' / f"{cp['arm']}_seed{cp['seed']}.json")
            pred = [r for r in result['predictions'] if r['language'] == lang]
            by[cp['arm'], cp['seed']] = pred
            metrics.append(dict(language=lang, seed=cp['seed'], arm=cp['arm'], **evaluate(pred)))
            allpred.extend((dict(seed=cp['seed'], arm=cp['arm'], **r) for r in pred))
        mm = [r for r in metrics if r['language'] == lang]
        summaries.extend((dict(language=lang, **r) for r in summarize(mm)))
        differences.extend((dict(language=lang, **r) for r in paired(mm)))
        cis.extend((dict(language=lang, **r) for r in uncertainty(by, load(drawpath))))
    csvsave(HERE / 'EVALUATION_PREDICTIONS.csv', allpred)
    csvsave(HERE / 'EVALUATION_METRICS.csv', [{**r, 'class_coverage': __import__('json').dumps(r['class_coverage'], sort_keys=True)} for r in metrics])
    csvsave(HERE / 'EVALUATION_SEED_SUMMARY.csv', summaries)
    csvsave(HERE / 'EVALUATION_PAIRED_DIFFERENCES.csv', differences)
    csvsave(HERE / 'EVALUATION_SUBJECT_UNCERTAINTY.csv', cis)
    save(HERE / 'EVALUATION_VERIFICATION.json', dict(status='PASS', frozen_checkpoints=6, registered_recordings=140, prediction_rows_including_abstentions=len(allpred), training=False, threshold_tuning=False, uncertainty='10000 historical shared paired-subject draws; fixed three-seed mean metrics, not independent seed predictions', limitation='Previously examined cohorts; percentile bootstrap is descriptive and may degenerate for perfect scores; excludes training/cohort-selection uncertainty'))
    print('Frozen evaluation reports complete')
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['validation', 'finalize', 'execute'])
    a = p.parse_args()
    {'validation': validation_inference, 'finalize': finalizer, 'execute': execute}[a.mode]()
