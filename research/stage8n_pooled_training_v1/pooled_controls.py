from research._paths import resolve as _ccv2_path
"""Preserved GRU/missingness models and pooled-weight duration control interface."""
import math
from shared import RecordingGRU, MissingnessOnly, LegacyDuration
from pooled_normalization import weighted_records

class DurationOnly(LegacyDuration):

    def fit_standardizer(self, records, ownership):
        weighted = weighted_records(records, ownership)
        values = [(math.log(r.duration), weight) for (r, weight) in weighted]
        mean = sum((x * weight for (x, weight) in values))
        sd = math.sqrt(sum((weight * (x - mean) ** 2 for (x, weight) in values)))
        self.mean.fill_(mean)
        self.scale.fill_(sd if sd > 1e-08 else 1.0)
        self.fitted_subjects = tuple(sorted({r.subject for (r, _) in weighted}))
