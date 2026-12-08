"""Generate tests/data/gd3_reference.npz with the frozen production code.

The production engine (methods.common_fd3.PartialGapEngine, the two-call
stage A in methods.two_call and IncrementalGap(exact_flips=True,
compiled=True) in methods.fusion.fusion) scores kept shots of a colour-code
cultivation circuit.  Most of its kept shots have more than 64 detection
events, so the package scores them on its interpreted path; the test
(tests/test_gd3_fallback.py) checks the package against these numbers.

The production engine takes the post-selected set from a coordinate
predicate.  This circuit uses another coordinate layout, so the predicate is
replaced by one that marks exactly the given post-selected detector ids (the
coordinates of those ids are checked to be unique), and the string-splitting
shadow map, which Caliper does not use, is skipped.  Nothing else changes.

Usage (run with the production environment's python, -I -B):
    python -I -B make_gd3_reference.py --production DIR --circuit FILE \
        --out tests/data/gd3_reference.npz [--shots 1000] [--seed 20261208]
DIR is the folder holding the production `methods` package.
"""
import argparse
import gzip
import os
import sys
import tempfile
import time

import numpy as np
import stim

PS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 20,
      22, 126, 131, 138, 352, 357, 583]
HIDDEN = list(range(1937, 2162))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--production', required=True)
    ap.add_argument('--circuit', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument("--shots", type=int, default=1000)
    ap.add_argument('--seed', type=int, default=20261208)
    a = ap.parse_args()
    sys.path.insert(0, os.path.abspath(a.production))
    from methods import common_fd3
    from methods import two_call as TC
    from methods.fusion.apsp import load_apsp
    from methods.fusion.fusion import IncrementalGap

    opener = gzip.open if a.circuit.endswith('.gz') else open
    with opener(a.circuit, 'rt') as fh:
        circuit = stim.Circuit(fh.read())
    d2c = circuit.get_detector_coordinates()
    ps_coords = {tuple(d2c[d]) for d in PS}
    assert len(ps_coords) == len(PS)
    assert all(tuple(c) not in ps_coords for d, c in d2c.items()
               if d not in PS), 'post-selected coordinates are not unique'
    common_fd3.is_postselected = lambda c: tuple(c) in ps_coords

    class Engine(common_fd3.PartialGapEngine):
        def _build_shadow_map(self, circuit):
            return {}

        def _check_shadow_map(self):
            pass

    eng = Engine(circuit, hidden_dets=HIDDEN)
    assert eng.ps_ids.tolist() == PS, eng.ps_ids

    class Adapter:
        def __init__(self, e):
            self.gap_matcher = e.gap_matcher
            self.N = e.W_gap
            self.obs_det = e.base
            self.hidden = e.hidden

    ad = Adapter(eng)
    with tempfile.TemporaryDirectory() as tables:
        T = load_apsp(ad, tables)
    ig = IncrementalGap(ad, T, exact_flips=True, compiled=True)

    nd = circuit.num_detectors
    smp = circuit.compile_detector_sampler(seed=a.seed)
    rows = []
    while sum(r.shape[0] for r in rows) < a.shots:
        d = smp.sample(4000)
        rows.append(d[~np.any(d[:, PS], axis=1)])
    full = np.vstack(rows)[:a.shots]
    assert eng.base == nd

    t0 = time.time()
    det0s, w0s, aux = TC.get_two_call(eng).prep_rows(full)
    ts = np.zeros(a.shots)
    R = np.zeros(a.shots)
    for i in range(a.shots):
        t, r = TC.caliper_shared_root_tc(eng, ig, det0s[i], w0s[i],
                                         aux[i])[:2]
        ts[i], R[i] = t, r
    wall = time.time() - t0
    ndef = det0s.sum(axis=1)
    print(f'{a.shots} shots, {wall / a.shots * 1e3:.1f} ms/shot, '
          f'defects in det0: median {np.median(ndef):.0f}, '
          f'> 63: {(ndef > 63).sum()}, compiled {ig.stats["compiled"]}, '
          f'bail {ig.stats["bail"]}')
    np.savez_compressed(
        a.out, packed=np.packbits(full, axis=1, bitorder='little'),
        tstar=ts, R=R, seed=a.seed, num_detectors=nd,
        postselected=np.array(PS), hidden=np.array(HIDDEN),
        graph_sha=_edge_hash(eng.gap_matcher))


def _edge_hash(matcher):
    import hashlib
    rows = []
    for u, v, at in matcher.edges():
        rows.append((int(u), -1 if v is None else int(v),
                     float(at['weight'])))
    blob = '\n'.join(f'{u} {v} {w!r}' for u, v, w in sorted(rows))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


if __name__ == '__main__':
    main()
