from research._paths import resolve as _ccv2_path
"""Four candidate-rank strata; eligibility and hash ranking stay unchanged."""
import hashlib
from bindings import WindowPolicy

def partition_candidates(candidates, window_indices):
    """Return four chronological, nonempty groups, or abstain below four.

    Group g uses candidate ranks [floor(g*n/4), floor((g+1)*n/4)).
    These are candidate-rank groups, not equal-duration recording quarters.
    """
    ids = sorted(candidates, key=lambda i: window_indices[i])
    if len(set(ids)) != len(ids) or len({window_indices[i] for i in ids}) != len(ids):
        raise ValueError('Duplicate candidate/window identity')
    if len(ids) < 4:
        return ()
    return tuple((tuple(ids[g * len(ids) // 4:(g + 1) * len(ids) // 4]) for g in range(4)))

class DistributedPolicy(WindowPolicy):

    def __post_init__(self):
        super().__post_init__()
        if self.count != 4:
            raise ValueError('Stage10A requires exactly four windows')

    def select(self, r, epoch=None):
        if epoch is not None and (type(epoch) is not int or epoch < 0):
            raise ValueError('Nonnegative training epoch required')
        groups = partition_candidates(self.eligible(r), r.window_indices)
        if not groups:
            return ()
        domain = 'stage8b-window-v1' if epoch is None else f'stage8c-train-window-v1|{epoch}'

        def rank(i):
            token = f'{domain}|{self.seed}|{r.subject}|{r.recording}|{r.window_indices[i]}'
            return (hashlib.sha256(token.encode()).hexdigest(), r.window_indices[i])
        return tuple((min(group, key=rank) for group in groups))

def policy_for(arm):
    if arm == 'A':
        return WindowPolicy()
    if arm == 'B':
        return DistributedPolicy()
    raise ValueError('Arm must be A or B')
