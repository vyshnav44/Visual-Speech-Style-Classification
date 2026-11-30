from research._paths import resolve as _ccv2_path
"""Versioned training-only CCv2 data interface; no model or training loop."""
from .core import FEATURES, Eligibility, RawDataset, Window, BalancedPairSampler, IneligiblePairsError, make_folds, normalization_scope, pair_inventory
from .saved import load_training40
from .torch_adapter import TorchWindowDataset, collate_windows, RemappedSampler
