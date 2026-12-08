"""Caliper: practical, mid-circuit post-selection in magic state
cultivation (arXiv:2610.06828).

    import caliper
    cal = caliper.Caliper(circuit)            # stim.Circuit
    s = cal.score(detection_events)           # (shots, num_detectors) bool
    s.R, s.tstar, s.kept                      # accept a kept shot if R >= tau
"""
from ._api import BAIL_NAMES, Caliper, Scores, check_sort_replicas

__version__ = "0.1.0"
__all__ = ["Caliper", "Scores", "check_sort_replicas", "BAIL_NAMES"]
