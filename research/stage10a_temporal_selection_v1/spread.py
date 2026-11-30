from research._paths import resolve as _ccv2_path
"""Selection-only temporal descriptions; these fields never enter model inputs."""
from collections import Counter, defaultdict
import statistics
from bindings import digest

def describe(records, policy, epoch=None):
    rows = []
    for r in records:
        selected = policy.select(r, epoch)
        if not selected:
            continue
        ids = [r.window_indices[i] for i in selected]
        candidates = [r.window_indices[i] for i in policy.eligible(r)]
        rows.append(dict(recording=r.recording, subject=r.subject, language=r.language, label=r.label, selected=ids, candidate_count=len(candidates), selected_envelope_fraction=(ids[-1] - ids[0] + 1) * 5 / r.duration, candidate_envelope_fraction=(candidates[-1] - candidates[0] + 1) * 5 / r.duration, recording_quarters=len({min(3, int((i * 5 + 2.5) * 4 / r.duration)) for i in ids})))
    grouped = defaultdict(list)
    for r in rows:
        grouped['overall'].append(r)
        grouped[r['language']].append(r)
        grouped[f"{r['language']}:{r['label']}"].append(r)
    summary = {}
    for (key, rr) in sorted(grouped.items()):
        summary[key] = dict(recordings=len(rr), median_selected_envelope_fraction=statistics.median((r['selected_envelope_fraction'] for r in rr)), median_candidate_envelope_fraction=statistics.median((r['candidate_envelope_fraction'] for r in rr)), selected_envelope_below_half=sum((r['selected_envelope_fraction'] < 0.5 for r in rr)), recording_quarters=dict(sorted(Counter((r['recording_quarters'] for r in rr)).items())))
    return dict(epoch=epoch, selection_sha256=digest([(r['recording'], r['selected']) for r in rows]), summary=summary, recordings=rows, definition='Envelope is first selected window start through last selected window end divided by duration; actual observation is exactly 20 seconds. Reporting metadata only.')
