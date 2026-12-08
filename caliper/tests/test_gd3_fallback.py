"""Colour-code cultivation circuit (end-to-end, d1=3): most kept shots have
more than 63 detection events in a context, beyond the C++ search, and are
scored on the interpreted path.  Reference: the frozen production code
(tests/reference/make_gd3_reference.py), 1,000 kept shots."""
import numpy as np

import caliper
from conftest import report


def test_gd3_against_production(gd3_reference):
    ref = gd3_reference
    cal = caliper.Caliper(ref['circuit'], postselected=ref['postselected'],
                          hidden=ref['hidden'])
    assert cal.graph_sha == ref['graph_sha']
    s = cal.score(ref['rows'])
    n = len(s.R)
    assert s.kept.all()
    eq_t = s.tstar == ref['tstar']
    eq_r = s.R == ref['R']
    codes = {caliper.BAIL_NAMES[i]: int(c) for i, c in enumerate(cal.bails)
             if c}
    report('gd3 fallback', n, f't* {eq_t.sum()}/{n}, R {eq_r.sum()}/{n}',
           float(np.max(np.abs(s.R - ref['R']))),
           f'fallback={int(s.fallback.sum())} {codes}')
    assert s.fallback.sum() > n // 2
    assert eq_t.all(), np.flatnonzero(~eq_t)[:20]
    assert eq_r.all(), np.flatnonzero(~eq_r)[:20]


def test_gd3_fast_mode(gd3_reference):
    ref = gd3_reference
    cal = caliper.Caliper(ref['circuit'], postselected=ref['postselected'],
                          hidden=ref['hidden'], mode='fast')
    s = cal.score(ref['rows'][:300])
    dr = np.abs(s.R - ref['R'][:300])
    report('gd3 fast', 300, f't* {int((s.tstar == ref["tstar"][:300]).sum())}'
           '/300', float(dr.max()))
    assert np.array_equal(s.tstar, ref['tstar'][:300])
    assert dr.max() <= 2e-12
