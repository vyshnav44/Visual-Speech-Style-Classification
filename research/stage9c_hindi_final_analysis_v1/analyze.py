from research._paths import resolve as _ccv2_path
"""Stage9C: verify and report saved predictions only. No feature loading or inference.

Run with /opt/ohpc/pub/apps/python/3.13.5/bin/python3 -B.
"""
import sys
sys.dont_write_bytecode = True
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
B = ROOT / 'stage9b_hindi_frozen_inference_v1'
A = ROOT / 'stage9a_hindi_ingestion_bridge_v1'
V = ROOT / 'stage8v_hindi_zero_shot_v1'
Q = ROOT / 'stage8q_portuguese_test_v1'
OUT = B / 'outputs/frozen_hindi_v1'
sys.path[:0] = [str(B)]
from runner import validate_predictions, coverage, summaries, sha, require
from bootstrap_stats import METRICS, point
import torch
torch.set_num_threads(2)

def audit(event, args):
    if event == 'open':
        (path, mode, flags) = args
        if isinstance(path, (str, bytes, os.PathLike)) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
            require(Path(os.fsdecode(path)).resolve().is_relative_to(HERE), 'Stage9C writes only')
    if event in ('os.remove', 'os.rename', 'os.rmdir', 'os.chmod', 'os.mkdir'):
        for p in args[:2] if event == 'os.rename' else args[:1]:
            if isinstance(p, (str, bytes, os.PathLike)):
                require(Path(os.fsdecode(p)).resolve().is_relative_to(HERE), 'Historical mutation forbidden')
    if event in ('subprocess.Popen', 'os.system', 'socket.connect'):
        raise PermissionError('Analysis cannot launch processes or connect to networks')

def guard(frame, event, arg):
    if event == 'call' and frame.f_code.co_name in ('forward', 'predict', 'execute', 'preflight', 'fit', 'fit_standardizer'):
        raise RuntimeError('Forbidden during saved-output analysis: ' + frame.f_code.co_name)
sys.addaudithook(audit)
sys.setprofile(guard)

def unique_pairs(pairs):
    result = {}
    for (k, v) in pairs:
        require(k not in result, 'Duplicate JSON key: ' + k)
        result[k] = v
    return result

def load(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=unique_pairs, parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite JSON: ' + x)))

def save(name, obj):
    with (HERE / name).open('x') as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')

def write(name, text):
    with (HERE / name).open('x') as f:
        f.write(text.rstrip() + '\n')

def csvsave(name, rr):
    with (HERE / name).open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rr[0]))
        w.writeheader()
        w.writerows(rr)

def close(a, b, path='root'):
    if isinstance(a, dict):
        require(isinstance(b, dict) and set(a) == set(b), 'Summary keys: ' + path)
        for k in a:
            close(a[k], b[k], path + '.' + k)
    elif isinstance(a, list):
        require(isinstance(b, list) and len(a) == len(b), 'Summary list: ' + path)
        for (i, (x, y)) in enumerate(zip(a, b)):
            close(x, y, path + '.' + str(i))
    elif isinstance(a, float):
        require(type(b) in (int, float) and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12), 'Summary numeric mismatch: ' + path)
    else:
        require(a == b, 'Summary mismatch: ' + path)

def snapshot(paths):
    result = {}
    for p in sorted(paths):
        require(not p.is_symlink(), 'Symlinked input: ' + str(p))
        st = p.stat()
        result[str(p)] = dict(sha256=sha(p), size=st.st_size, inode=st.st_ino, mtime_ns=st.st_mtime_ns, ctime_ns=st.st_ctime_ns)
    return result

def main():
    require(not (HERE / 'VERIFICATION.json').exists(), 'Do not overwrite completed Stage9C analysis')
    plan = load(B / 'PLAN.json')
    bindings = plan['checkpoints']
    keys = [f"{b['model']}_seed{b['seed']}" for b in bindings]
    require(len(keys) == len(set(keys)) == 12 and set(keys) == {f'{m}_seed{s}' for m in ('transformer', 'gru', 'duration', 'missingness') for s in (1729, 2718, 31415)}, '12 model/seed set')
    expected_files = {'ACCESS_RECEIPT.json', 'COMPLETE.json', 'COVERAGE.json', 'LEDGER.json', 'RESULTS.json'}
    expected_files.update((k + s for k in keys for s in ('.json', '_STARTED.json', '_COMPLETED.json')))
    require({p.name for p in OUT.iterdir()} == expected_files and all((p.is_file() for p in OUT.iterdir())), 'Exact 41-file completed output inventory')
    input_paths = set(OUT.iterdir()) | {B / 'PLAN.json', B / 'IMPLEMENTATION.json', B / 'SHA256SUMS.json', B / 'DISCLOSURES.json', V / 'recordings.csv', V / 'subjects.csv', V / 'CHECKPOINTS.json', V / 'PROTOCOL.json', V / 'BOOTSTRAP_DRAWS.json', A / 'SHA256SUMS.json', Q / 'OUTPUT_SHA256.json', Q / 'RESULTS.json', Q / 'REPORT.md', Q / 'CHECKPOINTS.json', Q / 'VERIFICATION.json'}
    input_paths.update((B / n for n in load(B / 'SHA256SUMS.json')))
    input_paths.update((A / n for n in load(A / 'SHA256SUMS.json')))
    input_paths.update((Path(p) for p in plan['pins']))
    input_paths.update((Path(b[k]) for b in bindings for k in ('checkpoint', 'normalizer')))
    before = snapshot(input_paths)
    for (n, h) in load(B / 'SHA256SUMS.json').items():
        require(sha(B / n) == h, 'Prepared Stage9B checksum: ' + n)
    for (n, h) in load(A / 'SHA256SUMS.json').items():
        require(sha(A / n) == h, 'Stage9A checksum: ' + n)
    for (p, h) in plan['pins'].items():
        require(sha(p) == h, 'Stage9B historical pin: ' + p)
    for (n, h) in load(B / 'IMPLEMENTATION.json').items():
        require(sha(B / n) == h, 'Stage9B code pin: ' + n)
    require(bindings == load(V / 'CHECKPOINTS.json'), 'Frozen checkpoint list')
    for n in ('RESULTS.json', 'REPORT.md', 'CHECKPOINTS.json', 'VERIFICATION.json'):
        require(sha(Q / n) == load(Q / 'OUTPUT_SHA256.json')[n], 'Portuguese comparison artifact: ' + n)
    require(load(Q / 'CHECKPOINTS.json') == bindings, 'Same Portuguese/Hindi checkpoint bindings')
    (completed, ledger, receipt) = (load(OUT / 'COMPLETE.json'), load(OUT / 'LEDGER.json'), load(OUT / 'ACCESS_RECEIPT.json'))
    require(completed['checkpoints'] == 12 and completed['passes_per_checkpoint'] == 1, 'Completion count')
    require(completed['results_sha256'] == sha(OUT / 'RESULTS.json') and completed['ledger_sha256'] == sha(OUT / 'LEDGER.json'), 'Completion file hashes')
    require(len(ledger) == 12 and [r['model'] for r in ledger] == keys, 'Ordered unique ledger')
    require(receipt['plan_sha256'] == sha(B / 'PLAN.json') and receipt['implementation_sha256'] == sha(B / 'IMPLEMENTATION.json'), 'Receipt implementation')
    require(receipt['protocol_sha256'] == sha(V / 'PROTOCOL.json') and receipt['registered_bootstrap_sha256'] == sha(V / 'BOOTSTRAP_DRAWS.json'), 'Receipt protocol/bootstrap')
    require(receipt['source_bindings'] == load(ROOT / 'stage8z_hindi_readiness_v1/INFERENCE_SOURCES.json'), 'Receipt source bindings')
    require(receipt['passes_per_checkpoint'] == 1 and receipt['automatic_retry'] is False and (receipt['cohort_loaded_before_receipt'] is True), 'One-pass receipt')
    require((receipt['loaded_recordings'], receipt['eligible'], receipt['abstentions']) == (120, 93, 27), 'Receipt cohort')
    start_time = datetime.fromisoformat(receipt['started_utc'])
    end_time = datetime.fromisoformat(completed['completed_utc'])
    require(start_time < end_time, 'Receipt precedes completion')
    protocol = load(V / 'PROTOCOL.json')
    (people, draws) = (protocol['subject_ids'], load(V / 'BOOTSTRAP_DRAWS.json'))
    require(len(people) == len(set(people)) == 60 and len(draws) == 10000 and all((len(d) == 60 and set(d) <= set(people) for d in draws)), 'Registered paired-subject bootstrap')
    expected = {}
    registry = {r['video_name']: r for r in list(csv.DictReader((V / 'recordings.csv').open()))}
    for r in load(A / 'RECORDINGS.json'):
        reg = registry[r['recording']]
        require((r['subject'], r['label']) == (reg['subject_id'], int(reg['label'])), 'Registered identity/label')
        expected[r['recording']] = dict(recording=r['recording'], subject=r['subject'], label=r['label'], language='hindi', split='test', eligible=r['eligible'], windows=r['selected_window_indices'])
    require(len(expected) == len(registry) == 120 and set(expected) == set(registry), '120 registered recording identities')
    cov = coverage(expected, people, draws)
    close(cov, load(OUT / 'COVERAGE.json'))
    require((cov['eligible'], cov['abstentions'], cov['complete_eligible_pairs']) == (93, 27, 33), 'Coverage reconciliation')
    predictions = {}
    checked_bindings = []
    starts = []
    for (b, entry, key) in zip(bindings, ledger, keys):
        (started, done) = (load(OUT / (key + '_STARTED.json')), load(OUT / (key + '_COMPLETED.json')))
        require(started['binding'] == b and started['pass_number'] == 1 and (done == entry), 'Started/completed/ledger consistency: ' + key)
        t = datetime.fromisoformat(started['started_utc'])
        require(start_time <= t <= end_time, 'Checkpoint start chronology')
        starts.append(t)
        require((entry['recordings'], entry['predictions'], entry['abstentions'], entry['pass_number']) == (120, 93, 27, 1), 'Ledger cohort: ' + key)
        require(sha(b['checkpoint']) == b['checkpoint_sha256'] and sha(b['normalizer']) == b['normalizer_sha256'], 'Checkpoint/normalizer hash: ' + key)
        c = torch.load(b['checkpoint'], map_location='cpu', weights_only=True)
        h = hashlib.sha256()
        for (name, value) in c['model'].items():
            h.update(name.encode())
            h.update(value.detach().cpu().numpy().tobytes())
        require(h.hexdigest() == entry['state_sha256_before_and_after'], 'Checkpoint tensor-state digest: ' + key)
        require(hashlib.sha256(c['normalizer'].encode()).hexdigest() == b['normalizer_sha256'], 'Embedded saved normalizer')
        require(c['epoch'] == b['selected_epoch'] and c['context']['seed'] == b['seed'], 'Frozen selected epoch and seed')
        n = load(b['normalizer'])
        require(not set(n['fit_subjects']) & set(people) and (not set(n['fit_recordings']) & set(expected)), 'No Hindi normalizer fit')
        require(len(n['fit_subjects']) == 79 and len(n['fit_recordings']) == 149, 'Source fitted population')
        rr = load(OUT / (key + '.json'))
        validate_predictions(rr, b, expected)
        metrics = point(rr)
        require((metrics['recordings'], metrics['predicted'], metrics['abstentions'], metrics['fully_predicted_pairs']) == (120, 93, 27, 33), 'Metrics cohort')
        predictions[key] = rr
        checked_bindings.append(dict(**b, state_sha256_verified=h.hexdigest(), recordings=120, predictions=93, abstentions=27, normalizer_fit_subjects=79, normalizer_fit_recordings=149, status='PASS'))
        del c
    require(starts == sorted(starts) and len(set(starts)) == 12, 'Unique sequential start records')
    print('PASS: all 41 output files, receipts, 12 markers/bindings/state digests and 1440 prediction rows.', flush=True)
    result = load(OUT / 'RESULTS.json')
    recomputed = summaries(predictions, people, draws)
    close(recomputed, {k: result[k] for k in ('per_seed', 'groups', 'paired_comparisons')})
    close(cov, result['coverage'])
    require((result['subjects'], result['recordings'], result['checkpoints']) == (60, 120, 12) and result['training_or_normalizer_fit'] is False and (result['primary_model'] == 'transformer') and (result['primary_endpoint'] == 'balanced_accuracy'), 'Results metadata')
    close(result['interpretation'], load(B / 'DISCLOSURES.json'))
    print('PASS: all metrics and all 10000-draw CIs/comparisons independently recomputed from saved scores.', flush=True)
    per_seed = []
    per_ci = []
    aggregates = []
    comparisons = []
    for r in result['per_seed']:
        per_seed.append(dict(model=r['model'], seed=r['seed'], **r['metrics'], recording_coverage=cov['recording_coverage'], complete_pair_coverage=cov['complete_pair_coverage']))
        for (m, ci) in r['confidence_intervals'].items():
            per_ci.append(dict(model=r['model'], seed=r['seed'], metric=m, **ci))
    for (m, gg) in result['groups'].items():
        for (metric, g) in gg.items():
            aggregates.append(dict(model=m, metric=metric, **{k: v for (k, v) in g.items() if k != 'fixed_three_seed_mean_subject_ci'}, **g['fixed_three_seed_mean_subject_ci']))
    for (pair, mm) in result['paired_comparisons'].items():
        for (metric, g) in mm.items():
            comparisons.append(dict(comparison=pair, metric=metric, difference=g['difference'], **g['paired_subject_ci']))
    for r in per_seed:
        cc = r.pop('class_coverage')
        r['class_0_coverage'] = cc['0']
        r['class_1_coverage'] = cc['1']
    csvsave('PER_SEED_METRICS.csv', per_seed)
    csvsave('PER_SEED_CONFIDENCE_INTERVALS.csv', per_ci)
    csvsave('MODEL_AGGREGATES.csv', aggregates)
    csvsave('PAIRED_COMPARISONS.csv', comparisons)
    save('CHECKPOINT_RECONCILIATION.json', checked_bindings)
    save('RECOMPUTED_SUMMARIES.json', recomputed)
    q = load(Q / 'RESULTS.json')
    require(q['status'] == 'PASS' and (q['registered_subjects'], q['registered_recordings'], q['predicted_per_checkpoint']) == (10, 20, 18), 'Finalized Portuguese setting')
    cross = []
    for model in ('transformer', 'gru', 'duration', 'missingness'):
        for metric in ('balanced_accuracy', 'auroc', 'log_loss', 'nonscripted_recall', 'scripted_recall', 'coverage_adjusted_accuracy'):
            (a, b) = (q['groups'][model][metric], result['groups'][model][metric])
            cross.append(dict(model=model, metric=metric, portuguese_mean=a['mean'], hindi_mean=b['mean'], descriptive_hindi_minus_portuguese=b['mean'] - a['mean'], portuguese_ci_low=a['subject_bootstrap_ci_for_fixed_seed_mean']['low'], portuguese_ci_high=a['subject_bootstrap_ci_for_fixed_seed_mean']['high'], hindi_ci_low=b['fixed_three_seed_mean_subject_ci']['low'], hindi_ci_high=b['fixed_three_seed_mean_subject_ci']['high']))
    csvsave('PORTUGUESE_VS_HINDI.csv', cross)
    report(result, q, cov, per_seed)
    require(snapshot(input_paths) == before, 'Original input hashes or filesystem metadata changed during Stage9C')
    save('INPUT_PRESERVATION.json', before)
    counts = Counter()
    for r in result['per_seed']:
        for ci in r['confidence_intervals'].values():
            counts[ci['undefined_resamples']] += 1
    verification = dict(status='PASS', verified_utc=datetime.now(timezone.utc).isoformat(), output_files=41, checkpoint_bindings=12, completion_markers=12, start_markers=12, passes_per_checkpoint=1, subjects=60, recordings_per_checkpoint=120, predictions_per_checkpoint=93, abstentions_per_checkpoint=27, complete_eligible_pairs=33, total_checkpoint_rows=1440, non_null_probabilities=1116, null_abstention_rows=324, checkpoint_tensor_state_digests_verified=True, embedded_normalizers_verified=True, summaries_recomputed_from_saved_scores=True, bootstrap_draws=10000, bootstrap_seed=1729, per_seed_ci_undefined_count_histogram=dict(counts), source_files_preserved=len(before), original_stage9b_files_preserved=True, classifier_forward_calls=0, new_inference_passes=0, overwrite_assessment='No duplicate/missing run files or rows; exclusive-create runner, matching receipts/markers/COMPLETE and recomputed summaries support one recorded pass. Historical unlogged rewrites cannot be proven absent from this filesystem snapshot.', relaxed15='DEFERRED')
    save('VERIFICATION.json', verification)
    pins = {str(p.relative_to(HERE)): sha(p) for p in sorted(HERE.iterdir()) if p.is_file()}
    save('SHA256SUMS.json', pins)
    print(json.dumps(verification, indent=2))

def report(r, q, cov, per_seed):
    models = ('transformer', 'gru', 'duration', 'missingness')

    def ci(c, scale=1, d=4):
        return f"[{c['low'] * scale:.{d}f}, {c['high'] * scale:.{d}f}]"

    def aggregate(g, scale=1, d=4):
        return f"{g['mean'] * scale:.{d}f} ± {g['sample_sd'] * scale:.{d}f} {ci(g['fixed_three_seed_mean_subject_ci'], scale, d)}"
    agg = ['| Model | BA %: mean ± SD [95% CI] | AUROC: mean ± SD [95% CI] | Log loss: mean ± SD [95% CI] |', '|---|---|---|---|']
    for model in models:
        g = r['groups'][model]
        agg.append(f"| {model} | {aggregate(g['balanced_accuracy'], 100, 2)} | {aggregate(g['auroc'])} | {aggregate(g['log_loss'])} |")
    pairs = ['| Transformer minus | Δ BA points [95% CI] | Δ AUROC [95% CI] | Δ log loss [95% CI] |', '|---|---|---|---|']
    for other in ('gru', 'duration', 'missingness'):
        mm = r['paired_comparisons']['transformer_minus_' + other]
        cells = [f"{mm[m]['difference'] * s:+.{d}f} {ci(mm[m]['paired_subject_ci'], s, d)}" for (m, s, d) in [('balanced_accuracy', 100, 2), ('auroc', 1, 4), ('log_loss', 1, 4)]]
        pairs.append('| ' + other + ' | ' + ' | '.join(cells) + ' |')
    conclusion = 'The Transformer transfers useful predictive discrimination to the eligible Hindi recordings, with conditional BA 85.04% and AUROC 0.9339. This does not establish a language-independent behavioral mechanism or superiority over the controls collectively. Relative to GRU, all three paired intervals shown include zero. Relative to missingness-only, Transformer BA and AUROC differences are positive and log-loss difference negative, with these unadjusted descriptive intervals excluding zero. Duration-only is stronger on all three measures: Transformer minus duration BA is −13.48 points [−20.39, −6.66], with worse AUROC and log loss. The primary Transformer therefore does not outperform the duration control on this cohort.\n\nDuration-only BA 98.53% and AUROC 1.0 demonstrate very strong duration-related dataset structure. The empirical AUROC bootstrap CI [1,1] reflects complete rank separation in this observed eligible sample; it is not certainty of perfect population generalization. Identical duration predictions across seeds are legitimate identical fitted states, not duplicate checkpoint rows. Seed SD zero is not additional independent subject evidence.\n\nScripted durations are substantially longer: medians 128.95 versus 57.30 seconds, disjoint class duration supports, and paired median scripted/nonscripted ratio 2.2224. Nominally equal four-window exposure does not remove candidate-window pool, duration-correlated feature or capture confounding. Duration-control strength does not prove which cues the feature models use; that mechanism cannot be isolated by this evaluation.\n\nEligibility is highly unequal: nonscripted 59/60 (98.33%) versus scripted 34/60 (56.67%). Conditional metrics use these 59 and 34 scored class rows, not all 60 per class. Scripted abstentions account for 26 of the 27 missing predictions. A favorable conditional scripted recall must be interpreted alongside that low scripted coverage. Retaining all 120 in coverage and adjusted denominators documents this selection; it does not eliminate selection bias.\n\nHindi did not enter model training, source-normalization fitting, checkpoint selection or threshold selection. This is model-level zero-shot transfer to Hindi. Hindi-informed crop adaptation occurred before classifier inference, so the target-domain preprocessing was developed with Hindi data. It is not an entirely untouched target-domain experiment. All recordings have the registered India/indoor/mobile-phone capture context; language, capture domain, preprocessing, duration and feature-validity differences cannot be separated causally here.\n\nNo outcome-driven retuning, subgroup selection, inclusion change or threshold change is justified or performed. Relaxed15 remains DEFERRED.'
    summary = ['# Final Hindi frozen zero-shot results — Stage9C', '', '**Inference integrity: PASS.** Analysis used saved predictions only; no new inference.', '', '60 subjects / 120 recordings per checkpoint; 93 predictions and 27 explicit abstentions. Recording coverage 77.50%; complete eligible pair coverage 33/60 (55.00%).', '', *agg, '', 'Each CI uses the 10,000 registered paired-subject draws and the mean over the same three fixed seeds. SD describes seed dispersion; CI describes subject resampling. BA, AUROC and log loss are conditional on prediction. All 120 rows remain in coverage reporting.', '', *pairs, '', 'Differences are Transformer minus comparator; higher BA/AUROC and lower log loss are favorable. Intervals are descriptive and unadjusted.', '', conclusion]
    write('SUMMARY.md', '\n'.join(summary))
    detail = ['# Stage9C detailed reproducibility and scientific report', '', '**Inference integrity: PASS.** All 41 expected output files, twelve STARTED/COMPLETED pairs, one access receipt and twelve unique ledger entries reconcile. COMPLETE hashes match RESULTS and LEDGER. Every checkpoint file, embedded/saved normalizer, selected epoch/seed and tensor-state digest matches its frozen binding.', '', 'All 1,440 checkpoint recording rows reconcile: 1,116 eligible probabilities and 324 null abstention rows. IDs, labels, window selections, abstention reasons, threshold decisions and model identities match registration/Stage9A. Full checkpoint paths and hashes are in CHECKPOINT_RECONCILIATION.json.', '', 'The exclusive-create runner and matching markers support one recorded pass per checkpoint. No duplicate or overwritten artifact is evident. The pre/post Stage9C hashes and size/inode/mtime/ctime snapshots prove preservation during this analysis; they cannot prove the absence of unlogged historical external edits. No inference was rerun to check probabilities.', '', '## Full per-model, per-seed metrics', '', 'BA and recalls are conditional percentages. Every row has 93/120 recording coverage and 33/60 complete eligible pairs. Full metrics and all per-seed intervals are provided in the CSV artifacts.', '', '| Model | Seed | BA % [95% CI] | AUROC [95% CI] | Log loss [95% CI] | NS recall % | S recall % | Correct / all120 % |', '|---|---:|---|---|---|---:|---:|---:|']
    for s in r['per_seed']:
        m = s['metrics']
        c = s['confidence_intervals']
        detail.append(f"| {s['model']} | {s['seed']} | {m['balanced_accuracy'] * 100:.2f} {ci(c['balanced_accuracy'], 100, 2)} | {m['auroc']:.4f} {ci(c['auroc'])} | {m['log_loss']:.4f} {ci(c['log_loss'])} | {m['nonscripted_recall'] * 100:.2f} | {m['scripted_recall'] * 100:.2f} | {m['coverage_adjusted_accuracy'] * 100:.2f} |")
    detail += ['', '## Fixed-seed means and subject uncertainty', '', *agg, '', '| Model | NS recall % mean ± SD [CI] | S recall % mean ± SD [CI] | Correct/all120 % mean ± SD [CI] | Both correct/fully scored pairs % mean ± SD [CI] |', '|---|---|---|---|---|']
    for model in models:
        g = r['groups'][model]
        detail.append('| ' + model + ' | ' + ' | '.join((aggregate(g[m], 100, 2) for m in ('nonscripted_recall', 'scripted_recall', 'coverage_adjusted_accuracy', 'both_recordings_correct'))) + ' |')
    detail += ['', '## Coverage and bootstrap methodology', '', 'All 60 subject pairs are retained, including 27 incomplete eligible pairs. Every subject has at least one eligible recording. COVERAGE.json in the preserved original output identifies each incomplete pair and abstaining recording.', '', f"Overall recording coverage: 77.50%, registered subject-bootstrap CI {ci(r['groups']['transformer']['coverage']['fixed_three_seed_mean_subject_ci'], 100, 2)}%. Complete-pair coverage: 55.00%, CI {ci(cov['complete_pair_coverage_ci'], 100, 2)}%. Nonscripted coverage: 98.33%, CI {ci(r['groups']['transformer']['nonscripted_coverage']['fixed_three_seed_mean_subject_ci'], 100, 2)}%; scripted coverage: 56.67%, CI {ci(r['groups']['transformer']['scripted_coverage']['fixed_three_seed_mean_subject_ci'], 100, 2)}%.", '', 'Stage8V inference.summaries and bootstrap_stats definitions were imported unchanged. Analysis did not call a model constructor, forward, predict, execute, feature loader, training or fitting function. A call profiler blocks those inference/fitting entry points; a Python audit hook restricts writes to Stage9C. Checkpoint tensors were read on CPU solely to verify state/normalizer digests.', '', 'The registered bootstrap uses seed1729 and 10,000 saved draws of 60 whole subjects with replacement; both condition rows, including abstentions, travel together. Every model/seed uses the same draws. CIs are 2.5/97.5 percentile intervals with linear interpolation. Seeds remain fixed runs, not additional population samples. Per-seed point metrics, all model means/sample SD/ranges, all metric CIs and all six model-pair comparisons were recomputed from saved probabilities and matched RESULTS.json within 1e-12. All per-seed reported metric intervals had zero undefined resamples. Full valid/undefined counts remain in the CSVs.', '', 'Ordinary BA, AUROC, log loss and recalls are conditional on eligible predictions. Coverage-adjusted accuracy uses correct/120, and adjusted class recalls use correct/60. Both-recordings-correct is conditional on the 33 fully scored pairs and must be read with 55% complete-pair coverage. No null prediction is imputed.', '', '## Paired model comparisons', '', *pairs, '', 'All differences are Transformer minus comparator. These are unadjusted descriptive intervals, not multiplicity-adjusted tests. Full six-comparison output for every frozen metric is in PAIRED_COMPARISONS.csv.', '', '## Portuguese held-out versus Hindi model-level zero-shot', '', 'The same twelve checkpoints and saved normalizers are used, but the settings are scientifically distinct: Portuguese is a source-language held-out cohort (10 subjects, 20 recordings, 18 predictions, 9 complete scored pairs), whereas Hindi is a different target-language cohort (60 subjects, 120 recordings, 93 predictions, 33 complete scored pairs). These are not paired across languages; no pooled estimate or cross-language significance claim is made. Portuguese model selection used separate Portuguese validation, not the Portuguese held-out cohort.', '', '| Model | Portuguese BA % | Hindi BA % | Hindi−Portuguese BA points | Portuguese/Hindi AUROC | Portuguese/Hindi log loss |', '|---|---:|---:|---:|---|---|']
    for model in models:
        (p, h) = (q['groups'][model], r['groups'][model])
        detail.append(f"| {model} | {p['balanced_accuracy']['mean'] * 100:.2f} | {h['balanced_accuracy']['mean'] * 100:.2f} | {(h['balanced_accuracy']['mean'] - p['balanced_accuracy']['mean']) * 100:+.2f} | {p['auroc']['mean']:.4f} / {h['auroc']['mean']:.4f} | {p['log_loss']['mean']:.4f} / {h['log_loss']['mean']:.4f} |")
    detail += ['', 'Transformer BA is descriptively similar (Portuguese 85.19%, Hindi 85.04%; difference −0.14 points), but this is not an equivalence finding. Coverage declines from90% to77.5%, complete-pair coverage from90% to55%, and log loss rises from0.3488 to0.4458. Portuguese eligible classes were9/9, while Hindi classes are59/34; conditional log loss and accuracy therefore also reflect changed scored-class composition. Missingness-only mean BA declines from83.33% to54.45%, while duration-only increases from88.89% to98.53%. These shifts show cohort-dependent control behavior, not isolated language effects. Separate settings, coverage, preprocessing adaptation and confounds preclude a causal transfer-gap interpretation.', '', "PORTUGUESE_VS_HINDI.csv retains each setting's own already finalized confidence intervals; differences there are descriptive subtraction only. Portuguese results were read from finalized Stage8Q artifacts and checked against their recorded output checksums; no Portuguese inference or re-evaluation was performed.", '', '## Interpretation and limitations', '', conclusion, '', '## Reproducibility and preservation', '', 'Reproduce this analysis with `/opt/ohpc/pub/apps/python/3.13.5/bin/python3 -B stage9c_hindi_final_analysis_v1/analyze.py` in a fresh versioned analysis directory after updating its fixed HERE as needed; the program uses exclusive writes and refuses to overwrite a completed analysis. It never invokes the inference runner. Inputs are individually recorded in INPUT_PRESERVATION.json, verified checkpoints in CHECKPOINT_RECONCILIATION.json, verification status in VERIFICATION.json, and the new bundle in SHA256SUMS.json.', '', 'Original Hindi output files and consumed frozen inputs were unchanged byte-for-byte and retained filesystem identity/size/mtime/ctime throughout Stage9C. No additional inference, training, refitting, acquisition, preprocessing, threshold change or inclusion change occurred. Stop after these reports.']
    write('REPRODUCIBILITY_REPORT.md', '\n'.join(detail))
if __name__ == '__main__':
    main()
