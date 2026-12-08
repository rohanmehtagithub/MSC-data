"""A circuit that is not a cultivation circuit: stim's d=3 rotated
surface-code memory, with a few detectors marked as post-selected and the
final data-readout detectors hidden."""
import numpy as np
import pytest
import stim

import caliper


@pytest.fixture(scope='module')
def surface():
    c = stim.Circuit.generated('surface_code:rotated_memory_z', distance=3,
                               rounds=4, after_clifford_depolarization=2e-3,
                               before_round_data_depolarization=2e-3,
                               before_measure_flip_probability=2e-3,
                               after_reset_flip_probability=2e-3)
    nd = c.num_detectors
    ps = [0, 1, 2, 3]                      # the first-round Z checks
    d2c = c.get_detector_coordinates()
    tmax = max(v[2] for v in d2c.values())
    hidden = [d for d, v in d2c.items() if v[2] == tmax]
    rows = c.compile_detector_sampler(seed=2026).sample(3000)
    return c, nd, ps, hidden, rows


def test_defaults_on_three_coordinate_circuit(surface):
    c, nd, ps, hidden, rows = surface
    cal = caliper.Caliper(c)
    assert len(cal.postselected) == 0          # 3 coordinates: none
    assert cal.hidden.tolist() == hidden       # the last time layer
    s = cal.score(rows)
    assert s.kept.all() and np.isfinite(s.R).all()


def test_scores_and_paths_agree(surface):
    c, nd, ps, hidden, rows = surface
    cal = caliper.Caliper(c, postselected=ps, hidden=hidden)
    s = cal.score(rows)
    assert np.array_equal(s.kept, ~rows[:, ps].any(axis=1))
    k = s.kept
    assert 0.5 < k.mean() < 1.0
    assert np.isfinite(s.R[k]).all() and np.isfinite(s.tstar[k]).all()
    assert np.isnan(s.R[~k]).all()
    # the interpreted path gives the same numbers
    ref = caliper.Caliper(c, postselected=ps, hidden=hidden, use_cpp=False)
    r = ref.score(rows[:600])
    assert np.array_equal(r.R, s.R[:600], equal_nan=True)
    assert np.array_equal(r.tstar, s.tstar[:600], equal_nan=True)
    # fast mode
    f = caliper.Caliper(c, postselected=ps, hidden=hidden, mode='fast')
    fs = f.score(rows)
    assert np.array_equal(fs.tstar, s.tstar, equal_nan=True)
    assert np.nanmax(np.abs(fs.R - s.R)) <= 2e-12
    # a quiet shot is accepted at any threshold the noisy ones reach
    quiet = np.zeros(nd, bool)
    q = cal.score(quiet)
    assert bool(q.kept) and q.R >= np.nanmedian(s.R)


def test_score_separates_errors(surface):
    """Shots a standard decoder gets wrong score lower on average."""
    import pymatching
    c, nd, ps, hidden, _ = surface
    cal = caliper.Caliper(c, postselected=ps, hidden=hidden)
    dets, obs = c.compile_detector_sampler(seed=5).sample(
        20000, separate_observables=True)
    s = cal.score(dets, closed_gap=True)
    k = s.kept
    m = pymatching.Matching.from_detector_error_model(
        c.detector_error_model(decompose_errors=True))
    wrong = (m.decode_batch(dets)[:, 0] != obs[:, 0]) & k
    right = ~wrong & k
    assert wrong.sum() >= 20
    assert np.mean(s.R[wrong]) < np.mean(s.R[right])
    assert np.isfinite(s.closed_gap[k]).all() and (s.closed_gap[k] >= 0).all()
    assert np.isnan(s.closed_gap[~k]).all()


def test_input_validation(surface):
    c, nd, ps, hidden, rows = surface
    cal = caliper.Caliper(c, postselected=ps, hidden=hidden)
    with pytest.raises(ValueError):
        cal.score(rows[:, :-1])
    with pytest.raises(TypeError):
        cal.score(rows.astype(np.int64), bit_packed=True)
    with pytest.raises(ValueError):
        caliper.Caliper(c, postselected=[0], hidden=[0, 1])
    with pytest.raises(ValueError):
        caliper.Caliper(c, hidden=[5, 3])
    with pytest.raises(ValueError):
        caliper.Caliper(c, mode='nope')
    two_obs = c.copy()
    two_obs.append('OBSERVABLE_INCLUDE', [stim.target_rec(-1)], 1)
    with pytest.raises(ValueError):
        caliper.Caliper(two_obs)
    # 0/1 integers are accepted like booleans
    a = cal.score(rows[:50])
    b = cal.score(rows[:50].astype(np.int8))
    assert np.array_equal(a.R, b.R, equal_nan=True)
