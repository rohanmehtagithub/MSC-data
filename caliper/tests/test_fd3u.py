"""fd3 unitary-growth circuit: every one of the 10,000 fixture shots
against the production numbers."""
import numpy as np

import caliper
from conftest import report


def test_graph_hash(fd3u_cal, fd3u_fixture):
    assert fd3u_cal.graph_sha == fd3u_fixture['graph_sha']


def test_default_sets(fd3u_cal):
    assert len(fd3u_cal.postselected) == 26
    assert fd3u_cal.hidden.tolist() == list(range(157, 325))
    assert fd3u_cal.cpp_prep and fd3u_cal.cpp_search


def test_exact_bitwise_all_shots(fd3u_cal, fd3u_fixture):
    s = fd3u_cal.score(fd3u_fixture['rows'])
    n = len(s.R)
    assert n == 10_000 and s.kept.all()
    eq_t = s.tstar == fd3u_fixture['tstar']
    eq_r = s.R == fd3u_fixture['R']
    report('fd3u exact', n, f't* {eq_t.sum()}/{n}, R {eq_r.sum()}/{n}',
           float(np.max(np.abs(s.R - fd3u_fixture['R']))),
           f'fallback={int(s.fallback.sum())}')
    assert eq_t.all(), np.flatnonzero(~eq_t)[:20]
    assert eq_r.all(), np.flatnonzero(~eq_r)[:20]


def test_fast_mode_all_shots(fd3u_circuit, fd3u_fixture):
    cal = caliper.Caliper(fd3u_circuit, mode='fast')
    s = cal.score(fd3u_fixture['rows'])
    dr = np.abs(s.R - fd3u_fixture['R'])
    eq_t = s.tstar == fd3u_fixture['tstar']
    report('fd3u fast', len(dr), f't* {eq_t.sum()}/{len(dr)}',
           float(dr.max()))
    assert eq_t.all(), np.flatnonzero(~eq_t)[:20]
    assert dr.max() <= 2e-12, np.flatnonzero(dr > 2e-12)[:20]


def test_bit_packed_input(fd3u_cal, fd3u_fixture):
    rows = fd3u_fixture['rows'][:500]
    packed = np.packbits(rows, axis=1, bitorder='little')
    a = fd3u_cal.score(rows)
    b = fd3u_cal.score(packed, bit_packed=True)
    assert np.array_equal(a.R, b.R) and np.array_equal(a.tstar, b.tstar)


def test_stim_bit_packed_sampler_layout(fd3u_circuit, fd3u_cal):
    smp = fd3u_circuit.compile_detector_sampler(seed=7)
    packed = smp.sample(300, bit_packed=True)
    smp = fd3u_circuit.compile_detector_sampler(seed=7)
    rows = smp.sample(300)
    a = fd3u_cal.score(packed, bit_packed=True)
    b = fd3u_cal.score(rows)
    assert np.array_equal(a.kept, b.kept)
    assert np.array_equal(a.R, b.R, equal_nan=True)


def test_single_shot(fd3u_cal, fd3u_fixture):
    rows = fd3u_fixture['rows']
    for i in (0, 1, 17, 4242):
        s = fd3u_cal.score(rows[i])
        assert np.ndim(s.R) == 0 and np.ndim(s.tstar) == 0
        assert s.R == fd3u_fixture['R'][i]
        assert s.tstar == fd3u_fixture['tstar'][i]
        assert bool(s.kept) and not bool(s.fallback)


def test_interpreted_path_subset(fd3u_circuit, fd3u_fixture):
    """use_cpp=False: stage A, B and C all on the interpreted path."""
    cal = caliper.Caliper(fd3u_circuit, use_cpp=False)
    n = 1500
    s = cal.score(fd3u_fixture['rows'][:n])
    eq_t = s.tstar == fd3u_fixture['tstar'][:n]
    eq_r = s.R == fd3u_fixture['R'][:n]
    report('fd3u interpreted', n, f't* {eq_t.sum()}/{n}, R {eq_r.sum()}/{n}')
    assert s.fallback.all()
    assert eq_t.all() and eq_r.all()


def test_discarded_shots(fd3u_circuit, fd3u_cal):
    smp = fd3u_circuit.compile_detector_sampler(seed=11)
    rows = smp.sample(2000)
    s = fd3u_cal.score(rows)
    ps = fd3u_cal.postselected
    assert np.array_equal(s.kept, ~rows[:, ps].any(axis=1))
    assert np.isnan(s.R[~s.kept]).all() and np.isnan(s.tstar[~s.kept]).all()
    assert np.isfinite(s.R[s.kept]).all()
    # kept shots scored alone give the same numbers
    k = fd3u_cal.score(rows[s.kept])
    assert np.array_equal(k.R, s.R[s.kept])


def test_closed_gap(fd3u_cal, fd3u_fixture):
    rows = fd3u_fixture['rows'][:3000]
    s = fd3u_cal.score(rows, closed_gap=True)
    full = rows.astype(np.uint8)
    py = fd3u_cal._py_closed_gap(full)
    assert np.array_equal(s.closed_gap, py)
    assert np.all(s.closed_gap >= 0)


def test_cache_dir(fd3u_circuit, fd3u_fixture, tmp_path):
    """cache_dir stores the distance table keyed by the graph hash; nothing
    is written without it."""
    a = caliper.Caliper(fd3u_circuit, cache_dir=str(tmp_path))
    files = list(tmp_path.iterdir())
    assert [f.name for f in files] == [f'caliper_apsp_{a.graph_sha}.npy']
    b = caliper.Caliper(fd3u_circuit, cache_dir=str(tmp_path))
    assert np.array_equal(a.T, b.T)
    s = b.score(fd3u_fixture['rows'][:500])
    assert np.array_equal(s.R, fd3u_fixture['R'][:500])
