"""The Caliper object: per-shot score R and guaranteed value t*.

Pipeline per kept shot (names as in the method write-up):

  stage A  two decoder runs: the most likely hidden completion h0 of the
           visible record, the class of its minimum-weight correction, and
           w0(h0), w1(h0);
  stage B  the search over completions, admission test, depth <= max_depth;
  stage C  the score R = log T - log F over the table, and t* = the
           smallest w1 in the table.

Stage A runs in C++ (caliper._prep); stages B and C in C++ (caliper._core).
Any shot the C++ search cannot finish exactly (more than 63 defects in a
context, a solver refusal, a capacity limit, ...) is scored on the
interpreted production path (caliper._reference), which gives the same
answer; `Scores.fallback` marks those shots.
"""
import threading
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
import stim

from . import _graphs

try:
    from . import _core, _prep
    _EXT_ERROR = None
except ImportError as _e:   # pragma: no cover - only without a build
    _core = _prep = None
    _EXT_ERROR = _e

# production search configuration (IncrementalGap defaults)
K = 12
MAX_ROUNDS = 14
TOL_STEPS = 6
TRACK_CAP = 5
SLACK_T = 2.5
SLACK_G = 2.5
MARGIN = 5.0
TOL = 1e-4
MEMOCAP = 2048
NSMALL = 4096

_MODES = {'exact': 0, 'fast': 2}

BAIL_NAMES = {
    0: 'ok', 2: 'defects', 3: 'mask', 4: 'nonconv', 5: 'solver',
    6: 'notexact', 7: 'hint', 8: 'stale', 9: 'nodes', 10: 'sort',
    11: 'seen', 12: 'obs', 13: 'memo', 14: 'pairs', 15: 'ctx'}


@dataclass
class Scores:
    """Per-shot results.  For a batch every field is an array over the input
    shots; for a single shot (1-D input) every field is a scalar.

    R          score log T - log F (nats); NaN on discarded shots.  A shot
               is accepted at threshold tau when R >= tau.
    tstar      t*, the smallest w1 in the table (nats); NaN on discarded.
    kept       the shot passed hard post-selection (no post-selected
               detector fired).
    fallback   the shot was scored on the interpreted path.
    closed_gap |w1 - w0| of the closed-boundary decode of the full record
               (hidden detectors included); only when requested, NaN on
               discarded shots.
    """
    R: np.ndarray
    tstar: np.ndarray
    kept: np.ndarray
    fallback: np.ndarray
    closed_gap: Optional[np.ndarray] = None


# ---------------------------------------------------------------------------
# library replicas: the C++ search replicates numpy's and numba's argsort
# tie order; check them against the libraries actually installed.
# ---------------------------------------------------------------------------
_SORT_OK = None


def _sort_cases():
    rng = np.random.default_rng(20260819)
    cases = []
    for n in (0, 1, 2, 3, 15, 16, 17, 31, 40, 63, 64, 129, 257, 400):
        cases.append(np.zeros(n))
        cases.append(np.arange(n, dtype=np.float64))
        cases.append(-np.arange(n, dtype=np.float64))
        cases.append((np.arange(n) % 2).astype(np.float64))
        cases.append((np.arange(n) % 3).astype(np.float64))
    for _ in range(400):
        n = int(rng.integers(0, 60))
        nv = int(rng.integers(1, max(2, n + 1)))
        vals = rng.normal(size=nv)
        cases.append(vals[rng.integers(0, nv, size=n)] if n
                     else np.zeros(0))
    for _ in range(100):
        n = int(rng.integers(100, 600))
        nv = int(rng.integers(1, 20))
        vals = np.append(rng.normal(size=nv), np.inf)
        cases.append(vals[rng.integers(0, nv + 1, size=n)])
    return [np.ascontiguousarray(v, np.float64) for v in cases]


def check_sort_replicas():
    """True iff the C++ replicas of np.argsort and of numba's np.argsort
    reproduce the installed numpy and numba on tie-heavy inputs."""
    global _SORT_OK
    if _SORT_OK is not None:
        return _SORT_OK
    from numba import njit

    @njit(cache=False)
    def nb_argsort(v):
        return np.argsort(v)

    ok = True
    for v in _sort_cases():
        if not np.array_equal(_core.npy_argsort(v), np.argsort(v)):
            ok = False
            break
        if v.shape[0] <= 64 and not np.array_equal(_core.nb_argsort(v),
                                                   nb_argsort(v)):
            ok = False
            break
    _SORT_OK = ok
    return ok


def _as_circuit(circuit):
    if isinstance(circuit, stim.Circuit):
        return circuit
    if isinstance(circuit, str):
        return stim.Circuit(circuit)
    raise TypeError('circuit must be a stim.Circuit (or its text)')


class Caliper:
    """Caliper post-selection score for one circuit.

    Args:
        circuit: the stim circuit, including the final noiseless round whose
            detectors are hidden (post-decision).  One logical observable.
        postselected: detector ids discarded on (hard post-selection).
            Default: the coordinate convention of the cultivation circuits
            (no coordinates, or a 4th coordinate > 0).
        hidden: detector ids not yet measured at the decision point
            (post-decision), strictly ascending.  Default: the
            non-post-selected detectors at the largest time coordinate.
        max_depth: depth limit k of the search (production: 5).
        mode: 'exact' (default) is bitwise the production score; 'fast'
            sums the two terms of R in a different order (t* bitwise, R
            within 2e-12 nats), which is about a third faster.
        cache_dir: optional directory for the distance table (keyed by the
            graph hash).  Default None: nothing is written to disk.
        use_cpp: set False to score every shot on the interpreted path.
    """

    def __init__(self, circuit, *, postselected=None, hidden=None,
                 max_depth: int = 5, mode: str = 'exact',
                 cache_dir: Optional[str] = None, use_cpp: bool = True):
        circuit = _as_circuit(circuit)
        if mode not in _MODES:
            raise ValueError(f"mode must be one of {sorted(_MODES)}")
        if int(max_depth) < 1:
            raise ValueError('max_depth must be >= 1')
        self.mode = mode
        self.max_depth = int(max_depth)
        self.num_detectors = circuit.num_detectors
        if postselected is None:
            postselected = _graphs.default_postselected(circuit)
        if hidden is None:
            hidden = _graphs.default_hidden(circuit, postselected)
        g = _graphs.Graphs(circuit, postselected, hidden)
        self.graphs = g
        self.postselected = g.ps_ids
        self.hidden = g.hidden
        self.graph_sha = _graphs.edge_hash(g.gap_matcher)
        self.T = self._distance_table(cache_dir)
        self.THid = np.ascontiguousarray(self.T[self.hidden])
        self.THB = np.ascontiguousarray(self.THid[:, g.N])
        self.stats = dict(shots=0, kept=0, fallback=0, md_fallback=0,
                          prep_fallback=0)
        self.bails = np.zeros(32, np.int64)

        self._lock = threading.Lock()
        self._engines = []           # [(PrepEngine, Engine or None)]
        self._ig = None
        self._tc = None
        self._blobs = None
        self.cpp_prep = False
        self.cpp_search = False
        self.cpp_reason = None
        if use_cpp:
            self._init_cpp()
        else:
            self.cpp_reason = 'use_cpp=False'

    # ------------------------------------------------------------------
    def _distance_table(self, cache_dir):
        if cache_dir is None:
            return _graphs.apsp(self.graphs)
        import os
        os.makedirs(cache_dir, exist_ok=True)
        path = os.path.join(cache_dir, f'caliper_apsp_{self.graph_sha}.npy')
        if os.path.exists(path):
            T = np.load(path)
            n = self.graphs.N + 1
            if T.shape == (n, n) and T.dtype == np.float64:
                return T
        T = _graphs.apsp(self.graphs)
        tmp = path + f'.tmp{os.getpid()}.npy'
        np.save(tmp, T)
        os.replace(tmp, path)
        return T

    def _cfg(self):
        H = len(self.hidden)
        rounds_cap = MAX_ROUNDS + 4
        cfg = np.array([
            K, self.max_depth, MAX_ROUNDS, TOL_STEPS, TRACK_CAP,
            self.graphs.N, self.graphs.obs_det, H, (H + 63) // 64,
            64, 64, 2 * rounds_cap, rounds_cap * 11 + 2, MEMOCAP,
            rounds_cap * H + 1, NSMALL], dtype=np.int64)
        cfgf = np.array([SLACK_T, SLACK_G, MARGIN, TOL], dtype=np.float64)
        return cfg, cfgf

    def _init_cpp(self):
        if _core is None:
            self.cpp_reason = f'extensions not importable: {_EXT_ERROR}'
            warnings.warn('caliper: C++ extensions unavailable, every shot '
                          'runs on the interpreted path')
            return
        g = self.graphs
        self._blobs = (_graphs.graph_blob(g.gap_matcher),
                       _graphs.graph_blob(g.free_matcher))
        try:
            self._new_prep()
            self.cpp_prep = True
        except (RuntimeError, ValueError) as e:
            self.cpp_reason = f'stage A: {e}'
            warnings.warn(f'caliper: C++ stage A unavailable ({e}); every '
                          'shot runs on the interpreted path')
            return
        if g.obs_det != g.N - 1:
            self.cpp_reason = 'observable node is not the last node'
        elif not check_sort_replicas():
            self.cpp_reason = ('the installed numpy/numba argsort tie order '
                               'differs from the C++ replica')
        else:
            try:
                self._new_search()
                self.cpp_search = True
            except (RuntimeError, ValueError) as e:
                self.cpp_reason = f'search: {e}'
        if not self.cpp_search:
            warnings.warn(f'caliper: C++ search disabled ({self.cpp_reason});'
                          ' stages B and C run on the interpreted path')
        self._engines.append((self._prep0, self._search0))

    def _new_prep(self):
        g = self.graphs
        self._prep0 = _prep.PrepEngine(
            self._blobs[0], self._blobs[1], g.base, g.W_gap, g.W_free,
            g.obs_det, np.ascontiguousarray(self.hidden, np.int64))
        self._search0 = None
        return self._prep0

    def _new_search(self):
        cfg, cfgf = self._cfg()
        self._search0 = _core.Engine(
            self.T, self.THid, self.THB,
            np.ascontiguousarray(self.hidden, np.int64), cfg, cfgf,
            _MODES[self.mode])
        return self._search0

    def _engine_pair(self, i):
        """Engines for worker i (one PrepEngine and one search Engine per
        thread: neither is safe to share between threads)."""
        while len(self._engines) <= i:
            g = self.graphs
            p = _prep.PrepEngine(
                self._blobs[0], self._blobs[1], g.base, g.W_gap, g.W_free,
                g.obs_det, np.ascontiguousarray(self.hidden, np.int64))
            s = None
            if self.cpp_search:
                cfg, cfgf = self._cfg()
                s = _core.Engine(self.T, self.THid, self.THB,
                                 np.ascontiguousarray(self.hidden, np.int64),
                                 cfg, cfgf, _MODES[self.mode])
            self._engines.append((p, s))
        return self._engines[i]

    # ---- interpreted path (lazy: importing it compiles numba kernels) ----
    def _reference(self):
        if self._ig is None:
            from ._reference.fusion import IncrementalGap
            from ._reference.two_call import TwoCall
            self._ig = IncrementalGap(
                self.graphs, self.T, margin=MARGIN, K=K,
                max_depth=self.max_depth, max_rounds=MAX_ROUNDS,
                tol_steps=TOL_STEPS, slack_t=SLACK_T, slack_g=SLACK_G,
                track_cap=TRACK_CAP, warm_cap=0, exact_flips=True)
            self._tc = TwoCall(self.graphs)
        return self._ig, self._tc

    # ------------------------------------------------------------------
    def _rows(self, dets, bit_packed):
        nd = self.num_detectors
        a = np.asarray(dets)
        single = a.ndim == 1
        if single:
            a = a[np.newaxis, :]
        if a.ndim != 2:
            raise ValueError('dets must be 1-D (one shot) or 2-D (shots)')
        if bit_packed:
            if a.dtype != np.uint8:
                raise TypeError('bit-packed dets must be uint8')
            if a.shape[1] != (nd + 7) // 8:
                raise ValueError(f'bit-packed shots must have '
                                 f'{(nd + 7) // 8} bytes, got {a.shape[1]}')
            rows = np.unpackbits(a, axis=1, count=nd, bitorder='little')
        else:
            if a.shape[1] != nd:
                raise ValueError(f'shots must have {nd} detectors, got '
                                 f'{a.shape[1]}')
            if a.dtype == np.bool_:
                rows = a.view(np.uint8)
            else:
                rows = (a != 0).astype(np.uint8)
        return rows, single

    def score(self, dets, *, bit_packed: bool = False,
              closed_gap: bool = False, threads: int = 1) -> Scores:
        """Score shots.

        Args:
            dets: detection events, (shots, num_detectors) bool / 0-1 ints,
                or (num_detectors,) for one shot.  With bit_packed=True,
                uint8 (shots, ceil(num_detectors/8)) little-endian bit
                packing (stim's `bit_packed=True` layout).
            closed_gap: also return the closed-boundary gap |w1 - w0| of the
                full record.
            threads: worker threads for the C++ stages (each with its own
                engines).  Shots that fall back to the interpreted path are
                scored afterwards on the calling thread.

        Concurrent calls on one Caliper are serialised.
        """
        rows, single = self._rows(dets, bit_packed)
        with self._lock:
            out = self._score_rows(rows, closed_gap, max(1, int(threads)))
        if single:
            out = Scores(*(None if f is None else f[0] for f in (
                out.R, out.tstar, out.kept, out.fallback, out.closed_gap)))
        return out

    def _score_rows(self, rows, want_gap, threads):
        n = rows.shape[0]
        g = self.graphs
        kept = ~np.any(rows[:, self.postselected], axis=1) \
            if len(self.postselected) else np.ones(n, bool)
        idx = np.flatnonzero(kept)
        nk = len(idx)
        full = np.zeros((nk, g.base), np.uint8)
        full[:, :rows.shape[1]] = rows[idx]

        tstar = np.full(n, np.nan)
        R = np.full(n, np.nan)
        fb = np.zeros(n, bool)
        gap = np.full(n, np.nan) if want_gap else None
        self.stats['shots'] += n
        self.stats['kept'] += nk
        if nk == 0:
            return Scores(R, tstar, kept, fb, gap)

        if self.cpp_prep:
            ts, Rs, bail, prep_out = self._cpp_batches(full, want_gap, threads)
        else:
            ts = np.full(nk, np.nan)
            Rs = np.full(nk, np.nan)
            bail = np.ones(nk, np.int64)
            prep_out = None

        todo = np.flatnonzero(bail != 0)
        if len(todo):
            self._interpreted(full, todo, prep_out, ts, Rs)
        tstar[idx] = ts
        R[idx] = Rs
        fb[idx[todo]] = True
        self.stats['fallback'] += len(todo)
        if want_gap:
            gap[idx] = (prep_out['gap'] if prep_out is not None
                        and 'gap' in prep_out else self._py_closed_gap(full))
        return Scores(R, tstar, kept, fb, gap)

    def _cpp_one(self, i, full, want_gap):
        prep, search = self._engine_pair(i)
        try:
            out = prep.prep_rows(full)
        except RuntimeError:
            return None
        if want_gap:
            out['gap'] = prep.closed_gap(full)['gap']
        nk = full.shape[0]
        if search is not None:
            ts, Rs, bail = search.run_batch(
                out['det0'].view(np.bool_), out['w0'], out['rmd0_flat'],
                out['rmd1_flat'], out['mdlen'])
        else:
            ts = np.full(nk, np.nan)
            Rs = np.full(nk, np.nan)
            bail = np.ones(nk, np.int64)
        return ts, Rs, bail, out

    def _cpp_batches(self, full, want_gap, threads):
        nk = full.shape[0]
        threads = min(threads, nk)
        if threads == 1:
            res = [self._cpp_one(0, full, want_gap)]
            parts = [slice(0, nk)]
        else:
            bounds = np.linspace(0, nk, threads + 1).astype(int)
            parts = [slice(bounds[i], bounds[i + 1]) for i in range(threads)]
            for i in range(threads):
                self._engine_pair(i)
            res = [None] * threads

            def work(i):
                res[i] = self._cpp_one(i, full[parts[i]], want_gap)
            th = [threading.Thread(target=work, args=(i,))
                  for i in range(threads)]
            for t in th:
                t.start()
            for t in th:
                t.join()
        if any(r is None for r in res):
            # stage A refused a shot (a state the C++ port treats as an
            # error); score the whole call on the interpreted path
            self.stats['prep_fallback'] += nk
            return (np.full(nk, np.nan), np.full(nk, np.nan),
                    np.ones(nk, np.int64), None)
        ts = np.concatenate([r[0] for r in res])
        Rs = np.concatenate([r[1] for r in res])
        bail = np.concatenate([r[2] for r in res])
        out = {}
        for key in ('det0', 'w0', 'cstar', 'md_fallback', 'mdlen'):
            out[key] = np.concatenate([r[3][key] for r in res])
        for key in ('rmd0_flat', 'rmd1_flat'):
            out[key] = np.concatenate([r[3][key] for r in res]).reshape(-1, 2)
        if want_gap:
            out['gap'] = np.concatenate([r[3]['gap'] for r in res])
        self.stats['md_fallback'] += int(out['md_fallback'].sum())
        np.add.at(self.bails, bail, 1)
        return ts, Rs, bail, out

    def _interpreted(self, full, todo, prep_out, ts, Rs):
        ig, tc = self._reference()
        if prep_out is not None:
            # stage A outputs from C++ (bitwise the interpreted stage A)
            mdlen = prep_out['mdlen']
            off = np.zeros((mdlen.shape[0] + 1, 2), np.int64)
            np.cumsum(mdlen, axis=0, out=off[1:])
            det0 = prep_out['det0']
            w0 = prep_out['w0']
            r0 = prep_out['rmd0_flat']
            r1 = prep_out['rmd1_flat']
            for i in todo:
                row = det0[i].astype(np.bool_)
                md0 = r0[off[i, 0]:off[i + 1, 0]]
                md1 = r1[off[i, 1]:off[i + 1, 1]]
                t, Rv, _ = ig.run(row, w0[i].copy(), root_md=(md0, md1))
                ts[i] = t
                Rs[i] = Rv
            return
        from ._reference.two_call import shared_root_md
        sub = full[todo].astype(np.bool_)
        det0s, w0s, aux = tc.prep_rows(sub)
        self.stats['md_fallback'] += sum(a.md_fallback for a in aux)
        for j, i in enumerate(todo):
            row, root_md = shared_root_md(self.graphs, tc, det0s[j], aux[j])
            t, Rv, _ = ig.run(row, w0s[j], root_md=root_md)
            ts[i] = t
            Rs[i] = Rv

    def _py_closed_gap(self, full):
        g = self.graphs
        n = full.shape[0]
        rows = np.zeros((2 * n, g.W_gap), dtype=bool)
        rows[:n, :g.base] = full
        rows[n:, :g.base] = full
        rows[n:, g.base] = True
        _, w = g.gap_matcher.decode_batch(rows, return_weights=True)
        w = w.reshape(2, n).T
        return np.abs(w[:, 1] - w[:, 0])

    def __repr__(self):
        return (f'Caliper(detectors={self.num_detectors}, '
                f'postselected={len(self.postselected)}, '
                f'hidden={len(self.hidden)}, max_depth={self.max_depth}, '
                f'mode={self.mode!r}, graph_sha={self.graph_sha!r}, '
                f'cpp_search={self.cpp_search})')
