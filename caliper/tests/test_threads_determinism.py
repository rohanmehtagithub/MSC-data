"""Repeat calls, worker threads and concurrent callers give the same
numbers."""
import threading

import numpy as np

import caliper


def test_repeat_calls_identical(fd3u_cal, fd3u_fixture):
    rows = fd3u_fixture['rows'][:2000]
    a = fd3u_cal.score(rows)
    b = fd3u_cal.score(rows)
    assert np.array_equal(a.R, b.R) and np.array_equal(a.tstar, b.tstar)
    # shot order and batch boundaries do not matter
    perm = np.random.default_rng(0).permutation(2000)
    c = fd3u_cal.score(rows[perm])
    assert np.array_equal(c.R, a.R[perm])
    d = np.concatenate([fd3u_cal.score(rows[i:i + 7]).R
                        for i in range(0, 2000, 7)])
    assert np.array_equal(d, a.R)


def test_worker_threads(fd3u_cal, fd3u_fixture):
    rows = fd3u_fixture['rows']
    for t in (2, 4, 7):
        s = fd3u_cal.score(rows, threads=t, closed_gap=True)
        assert np.array_equal(s.R, fd3u_fixture['R'])
        assert np.array_equal(s.tstar, fd3u_fixture['tstar'])


def test_concurrent_callers(fd3u_circuit, fd3u_fixture):
    cal = caliper.Caliper(fd3u_circuit)
    rows = fd3u_fixture['rows']
    out = {}

    def work(i):
        sl = slice(i * 1000, (i + 1) * 1000)
        out[i] = cal.score(rows[sl], threads=2)

    th = [threading.Thread(target=work, args=(i,)) for i in range(6)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    for i in range(6):
        sl = slice(i * 1000, (i + 1) * 1000)
        assert np.array_equal(out[i].R, fd3u_fixture['R'][sl])
        assert np.array_equal(out[i].tstar, fd3u_fixture['tstar'][sl])


def test_gd3_threads_with_fallbacks(gd3_reference):
    ref = gd3_reference
    cal = caliper.Caliper(ref['circuit'], postselected=ref['postselected'],
                          hidden=ref['hidden'])
    s = cal.score(ref['rows'][:400], threads=3)
    assert np.array_equal(s.R, ref['R'][:400])
    assert np.array_equal(s.tstar, ref['tstar'][:400])
