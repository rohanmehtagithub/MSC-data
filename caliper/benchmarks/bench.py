"""Time Caliper against the closed gap on the same shots; ratios only.

    python benchmarks/bench.py [--passes 5] [--compare-with DIR]

Shots: the 10,000 kept shots of tests/data/fd3u_10k.npz (fd3 unitary-growth
circuit).  Arms, timed in the same run, interleaved, minimum over passes of
the whole-batch time:

  closed      the closed-boundary gap |w1 - w0| of the full record
              (two decoder runs per shot, C++; the floor Caliper is
              compared against)
  exact       Caliper.score, mode='exact' (bitwise the production score)
  fast        Caliper.score, mode='fast'

Absolute times move by 2x between sessions on a shared machine, so only
ratios are printed, with `pmset -g | grep lowpowermode` and the load average
beside them.

--compare-with DIR: DIR is a caliper_plus_speed checkout with its built
extensions (core/caliper_plus_core.<ext>, prep/build/caliper_plus_prep.<ext>).
Its stage A + search are run on the same shots with the same tables, and
the ratio package / caliper_plus_speed is printed (engine calls only, and
the public score() call against the old engine calls).
"""
import argparse
import gzip
import importlib.machinery
import importlib.util
import os
import platform
import subprocess
import sys
import sysconfig
import tempfile
import time

import numpy as np
import stim

import caliper

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'tests', 'data')


def power_line():
    if platform.system() != 'Darwin':
        return 'lowpowermode n/a (not macOS)'
    try:
        out = subprocess.run(['pmset', '-g'], capture_output=True, text=True,
                             timeout=10).stdout
    except Exception as e:     # pragma: no cover
        return f'pmset failed: {e}'
    lines = [ln.strip() for ln in out.splitlines() if 'lowpowermode' in ln]
    return ' | '.join(lines) if lines else 'lowpowermode not reported'


def load_ext(name, path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    loader = importlib.machinery.ExtensionFileLoader(name, path)
    spec = importlib.util.spec_from_file_location(name, path,
                                                  loader=loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def best_of(arms, passes):
    """arms: dict name -> callable.  Interleaved; min wall time per arm."""
    best = {k: float('inf') for k in arms}
    for _ in range(passes):
        for k, f in arms.items():
            t0 = time.perf_counter()
            f()
            best[k] = min(best[k], time.perf_counter() - t0)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--passes', type=int, default=5)
    ap.add_argument('--compare-with', default=None)
    a = ap.parse_args()

    with gzip.open(os.path.join(DATA, 'fd3u.stim.gz'), 'rt') as fh:
        circuit = stim.Circuit(fh.read())
    fx = np.load(os.path.join(DATA, 'fd3u_10k.npz'))
    nd = circuit.num_detectors
    rows = np.unpackbits(fx['packed'], axis=1, count=nd + 1,
                         bitorder='little')[:, :nd].astype(bool)
    n = rows.shape[0]

    exact = caliper.Caliper(circuit, mode='exact')
    fast = caliper.Caliper(circuit, mode='fast')
    prep, sx = exact._engines[0]
    _, sf = fast._engines[0]
    full = rows.astype(np.uint8)

    # warm and check
    se = exact.score(rows)
    assert np.array_equal(se.R, fx['R']) and np.array_equal(se.tstar,
                                                            fx['tstar'])
    fast.score(rows)

    def eng_arm(search):
        def f():
            o = prep.prep_rows(full)
            search.run_batch(o['det0'].view(np.bool_), o['w0'],
                             o['rmd0_flat'], o['rmd1_flat'], o['mdlen'])
        return f

    arms = {
        'closed': lambda: prep.closed_gap(full),
        'exact': lambda: exact.score(rows),
        'fast': lambda: fast.score(rows),
        'exact_engine': eng_arm(sx),
        'fast_engine': eng_arm(sf),
    }

    old = None
    if a.compare_with:
        d = os.path.abspath(a.compare_with)
        ext = sysconfig.get_config_var('EXT_SUFFIX')
        oc = load_ext('caliper_plus_core',
                      os.path.join(d, 'core', 'caliper_plus_core' + ext))
        op = load_ext('caliper_plus_prep',
                      os.path.join(d, 'prep', 'build',
                                   'caliper_plus_prep' + ext))
        g = exact.graphs
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for nm, blob in zip(('gap', 'free'), exact._blobs):
                p = os.path.join(tmp, nm + '.graph')
                with open(p, 'wb') as fh:
                    fh.write(blob)
                paths.append(p)
            oprep = op.PrepEngine(paths[0], paths[1], g.base, g.W_gap,
                                  g.W_free, g.obs_det,
                                  np.ascontiguousarray(g.hidden, np.int64))
        cfg, cfgf = exact._cfg()
        args = (exact.T, exact.THid, exact.THB,
                np.ascontiguousarray(g.hidden, np.int64), cfg, cfgf)
        ox = oc.Engine(*args, 0)
        of = oc.Engine(*args, 2)

        def old_arm(search, mode):
            def f():
                o = oprep.prep_rows(full, 0, False, False, False, 0)
                return search.run_batch(o['det0'].view(np.bool_), o['w0'],
                                        o['rmd0_flat'], o['rmd1_flat'],
                                        o['mdlen'], False, mode)
            return f
        old = {'old_exact_engine': old_arm(ox, 0),
               'old_fast_engine': old_arm(of, 2),
               'old_closed': lambda: oprep.closed_gap(
                   full, np.zeros(0, np.uint8), False, 0)}
        r = old['old_exact_engine']()
        assert np.array_equal(r[1], fx['R']), 'old arm disagrees'
        arms.update(old)

    best = best_of(arms, a.passes)
    us = {k: v / n * 1e6 for k, v in best.items()}
    print(f'shots {n}, passes {a.passes}, {power_line()}, '
          f'load {os.getloadavg()[0]:.1f}, python {sys.version.split()[0]}')
    print('Caliper / closed gap (same shots, same run):')
    for k in ('exact', 'fast', 'exact_engine', 'fast_engine'):
        print(f'  {k:14s} {us[k] / us["closed"]:.2f}x')
    if old:
        print('package / caliper_plus_speed (same shots, same run):')
        print(f'  exact engine   {us["exact_engine"] / us["old_exact_engine"]:.3f}')
        print(f'  fast engine    {us["fast_engine"] / us["old_fast_engine"]:.3f}')
        print(f'  exact score()  {us["exact"] / us["old_exact_engine"]:.3f}')
        print(f'  fast score()   {us["fast"] / us["old_fast_engine"]:.3f}')
        print(f'  closed gap     {us["closed"] / us["old_closed"]:.3f}')


if __name__ == '__main__':
    main()
