"""Every route by which a shot leaves the C++ path still gives the
production answer (the fd3u fixture numbers, or the interpreted reference
where the route changes stage A on purpose)."""
import warnings

import numpy as np
import pytest

import caliper
from caliper import _api
from conftest import report

N = 2000


def _check(name, s, fx, n=N, extra=''):
    eq_t = s.tstar == fx['tstar'][:n]
    eq_r = s.R == fx['R'][:n]
    report(name, n, f't* {eq_t.sum()}/{n}, R {eq_r.sum()}/{n}',
           extra=f'fallback={int(s.fallback.sum())} {extra}')
    assert eq_t.all(), np.flatnonzero(~eq_t)[:20]
    assert eq_r.all(), np.flatnonzero(~eq_r)[:20]


def test_forced_search_bails(fd3u_circuit, fd3u_fixture, monkeypatch):
    """Shrink the exact solver's memo capacities: the C++ search bails
    (memo / solver codes) on the shots that need more, and those shots go to
    the interpreted path."""
    monkeypatch.setattr(_api, 'MEMOCAP', 4)
    monkeypatch.setattr(_api, 'NSMALL', 8)
    cal = caliper.Caliper(fd3u_circuit)
    s = cal.score(fd3u_fixture['rows'][:N])
    codes = {caliper.BAIL_NAMES[i]: int(c) for i, c in enumerate(cal.bails)
             if c and i}
    assert s.fallback.sum() > 0 and codes, codes
    _check('forced search bails', s, fd3u_fixture, extra=str(codes))


def test_every_shot_on_interpreted_search(fd3u_circuit, fd3u_fixture):
    """C++ stage A, interpreted stages B and C for every shot."""
    cal = caliper.Caliper(fd3u_circuit)
    p, _ = cal._engines[0]
    cal._engines[0] = (p, None)
    s = cal.score(fd3u_fixture['rows'][:N])
    assert s.fallback.all()
    _check('C++ stage A + interpreted search', s, fd3u_fixture)


def test_stage_a_refusal(fd3u_circuit, fd3u_fixture):
    """If C++ stage A raises on a batch, the batch is scored on the
    interpreted path from the start."""
    cal = caliper.Caliper(fd3u_circuit)
    p, sr = cal._engines[0]

    class Refuses:
        def prep_rows(self, full):
            raise RuntimeError('refused')

        def closed_gap(self, full):
            return p.closed_gap(full)
    cal._engines[0] = (Refuses(), sr)
    s = cal.score(fd3u_fixture['rows'][:500])
    assert s.fallback.all() and cal.stats['prep_fallback'] == 500
    _check('stage A refusal', s, fd3u_fixture, n=500)


def test_sort_replica_mismatch_disables_search(fd3u_circuit, fd3u_fixture,
                                               monkeypatch):
    monkeypatch.setattr(_api, '_SORT_OK', False)
    with pytest.warns(UserWarning, match='C\\+\\+ search disabled'):
        cal = caliper.Caliper(fd3u_circuit)
    assert cal.cpp_prep and not cal.cpp_search
    s = cal.score(fd3u_fixture['rows'][:500])
    assert s.fallback.all()
    _check('sort replica mismatch', s, fd3u_fixture, n=500)


def test_sort_replicas_match_installed_libraries():
    _api._SORT_OK = None
    assert caliper.check_sort_replicas()


def test_forced_md_fallback_matches_reference(fd3u_circuit, fd3u_fixture,
                                              monkeypatch):
    """C++ stage A with the matched-dets surgery switched off (every shot
    takes the real-decode fallback) against the interpreted stage A with
    TwoCall._surgery switched off the same way: identical stage-A outputs,
    identical scores."""
    from caliper._reference import two_call
    cal = caliper.Caliper(fd3u_circuit)
    prep, search = cal._engines[0]
    rows = fd3u_fixture['rows'][:N]
    full = rows.astype(np.uint8)
    out = prep.prep_rows(full, force_fallback=True)
    assert out['md_fallback'].all()

    monkeypatch.setattr(two_call.TwoCall, '_surgery',
                        lambda self, md_free, edges, cstar: (None, False))
    ig, tc = cal._reference()
    tc = two_call.TwoCall(cal.graphs)
    det0s, w0s, aux = tc.prep_rows(rows.copy())
    g = cal.graphs
    assert np.array_equal(out['det0'][:, :g.base].view(bool), det0s)
    assert np.array_equal(out['w0'], w0s)
    off = np.zeros((N + 1, 2), np.int64)
    np.cumsum(out['mdlen'], axis=0, out=off[1:])
    ts_ref = np.zeros(N)
    R_ref = np.zeros(N)
    for i in range(N):
        row, root_md = two_call.shared_root_md(g, tc, det0s[i], aux[i])
        md0 = out['rmd0_flat'][off[i, 0]:off[i + 1, 0]]
        md1 = out['rmd1_flat'][off[i, 1]:off[i + 1, 1]]
        assert np.array_equal(md0, root_md[0]) and \
            np.array_equal(md1, root_md[1]), i
        ts_ref[i], R_ref[i], _ = ig.run(row, w0s[i], root_md=root_md)
    ts, Rs, bail = search.run_batch(out['det0'].view(np.bool_), out['w0'],
                                    out['rmd0_flat'], out['rmd1_flat'],
                                    out['mdlen'])
    ok = bail == 0
    assert np.array_equal(ts[ok], ts_ref[ok])
    assert np.array_equal(Rs[ok], R_ref[ok])
    moved = int(np.sum(R_ref != fd3u_fixture['R'][:N]))
    report('forced md fallback', N, f'{int(ok.sum())}/{N} C++ = reference',
           extra=f'(R differs from the surgery arm on {moved} shots, '
                 'the production md row-order property)')


def test_certify_mode(fd3u_cal, fd3u_fixture):
    """certify=True runs production's literal 4-solve sequence next to the
    fused 2-solve one and cross-checks them."""
    prep, _ = fd3u_cal._engines[0]
    full = fd3u_fixture['rows'][:N].astype(np.uint8)
    a = prep.prep_rows(full)
    m0 = prep.n_weight_route_mismatch, prep.n_apsp_route_mismatch
    b = prep.prep_rows(full, certify=True)
    assert (prep.n_weight_route_mismatch, prep.n_apsp_route_mismatch) == m0
    for k in a:
        assert np.array_equal(a[k], b[k]), k


def test_stage_a_matches_interpreted(fd3u_cal, fd3u_fixture):
    """C++ stage A outputs equal the interpreted two-call stage A."""
    from caliper._reference import two_call
    prep, _ = fd3u_cal._engines[0]
    rows = fd3u_fixture['rows'][:N]
    out = prep.prep_rows(rows.astype(np.uint8))
    tc = two_call.TwoCall(fd3u_cal.graphs)
    det0s, w0s, aux = tc.prep_rows(rows.copy())
    g = fd3u_cal.graphs
    assert np.array_equal(out['det0'][:, :g.base].view(bool), det0s)
    assert np.array_equal(out['w0'], w0s)
    assert np.array_equal(out['cstar'], [a.cstar for a in aux])
    assert np.array_equal(out['md_fallback'].astype(bool),
                          [a.md_fallback for a in aux])


def test_hidden_above_search_limit(monkeypatch):
    """More than 512 hidden detectors: the C++ search refuses at
    construction, the interpreted path scores every shot."""
    import stim
    c = stim.Circuit.generated('surface_code:rotated_memory_x', distance=7,
                               rounds=12, after_clifford_depolarization=1e-3,
                               before_measure_flip_probability=1e-3)
    nd = c.num_detectors
    hidden = np.arange(nd - 530, nd)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        cal = caliper.Caliper(c, postselected=[], hidden=hidden)
    assert cal.cpp_prep and not cal.cpp_search
    rows = c.compile_detector_sampler(seed=3).sample(4)
    s = cal.score(rows)
    ref = caliper.Caliper(c, postselected=[], hidden=hidden, use_cpp=False)
    r = ref.score(rows)
    assert s.fallback.all()
    assert np.array_equal(s.R, r.R) and np.array_equal(s.tstar, r.tstar)
