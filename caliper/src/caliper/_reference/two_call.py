"""Caliper stage A, interpreted reference path (the production two-call
prep).

Two decoder runs per shot replace the three per-shot matcher records
(visible record on the free matcher, completed record det0 with obs = 0 and
with obs = 1):

  * sigma_h (ML completion) from the gadget edges of the free correction;
  * c* (the class of the minimum-weight correction) from the obs drain;
  * w0[c*] bitwise via pymatching's integer discretisation: every edge is
    quantised as round(w*C)*2 with C = (2^24-1)/max_abs_weight and the
    decode weight returned is total_int/(2C); the stripped free correction
    is an optimal class-c* correction of det0 with the same integer total,
    so summing the gap matcher's integer weights over it reproduces
    decode_batch's float exactly;
  * md_c* (matched-dets array of det0 decoded in class c*) by surgery on
    the free matched-dets pairs; when the surgery cannot certify a shot the
    shot falls back to a real decode of the derived-class record;
  * one real decode of det0 in class 1 - c* (w0[1-c*]).

caliper._prep is the C++ port of this module (2 solver calls per shot
instead of 4) and is checked against it in the tests.
"""
import numpy as np

NDW_HALF = float((1 << 24) - 1)     # pymatching 2.2.1 max half-edge weight


def _int_w(w, C):
    """C++ round(w*C) (half away from zero) times 2, as pymatching."""
    x = w * C
    if x >= 0.0:
        return int(np.floor(x + 0.5)) * 2
    return -int(np.floor(-x + 0.5)) * 2


class ShotTC:
    """Per-shot reconstruction bundle handed from stage A to the search."""
    __slots__ = ('cstar', 'md', 'md_fallback', 'gap_keys')

    def __init__(self, cstar, md, md_fallback, gap_keys):
        self.cstar = cstar            # class the free decode chose
        self.md = md                  # matched-dets of det0/obs=c*
        self.md_fallback = md_fallback
        self.gap_keys = gap_keys      # E_gap as sorted tuples, free order


class TwoCall:
    """Per-engine two-call state + per-shot reconstruction.

    Engine duck-typing: needs free_matcher, gap_matcher, hidden, W_free,
    base, W_gap and num_obs == 1 (the PartialGapEngine family; the
    production module also serves a second engine family whose free rows
    carry the sampled observable, which this package does not build).
    """

    def __init__(self, eng):
        assert getattr(eng, 'num_obs', 1) == 1
        self.eng = eng
        self.W_gap = int(eng.W_gap)
        assert self.W_gap > 0
        self.obs = int(eng.base)
        self.hidden = np.asarray(eng.hidden, dtype=np.int64)
        self.H = len(self.hidden)
        self.W_free = int(eng.W_free)
        assert self.W_free == self.W_gap + self.H

        gm = eng.gap_matcher
        wmax = 0.0
        for _u, _v, at in gm.edges():
            wmax = max(wmax, abs(float(at['weight'])))
        self.C_gap = NDW_HALF / wmax
        self.twoC_gap = self.C_gap * 2.0
        iw = {}
        for u, v, at in gm.edges():
            w = float(at['weight'])
            key = (int(u), -1) if v is None else \
                (min(int(u), int(v)), max(int(u), int(v)))
            iw[key] = _int_w(w, self.C_gap)
        self.gap_iw = iw

        fmax = 0.0
        for _u, _v, at in eng.free_matcher.edges():
            fmax = max(fmax, abs(float(at['weight'])))
        # C identity: shared edges quantize identically in both matchers
        # only if the max abs weight coincides; refuse to run otherwise.
        assert fmax == wmax, (
            'free/gap matcher max edge weights differ '
            f'({fmax!r} vs {wmax!r}); two-call w0 derivation would not '
            'be bitwise')

        self.drain_key = (self.obs, -1)
        self.stats = dict(shots=0, md_fallback=0, drain=0, flips=0,
                          cstar1=0, free_solves=0, real_solves=0)

    # ------------------------------------------------------------------
    def free_rows(self, vis_rows):
        """Free-decode rows exactly as ml_completion_batch builds them."""
        n = vis_rows.shape[0]
        rows = np.zeros((n, self.W_free), dtype=bool)
        rows[:, :vis_rows.shape[1]] = vis_rows
        return rows

    def _classify_edges(self, edges):
        """Split the free correction into flips / drain / E_gap keys.
        Keys are sorted tuples ((-1, x) for boundary), in edge-row order."""
        flips = []
        drain = False
        gap_keys = []
        W = self.W_gap
        for e in edges:
            a, b = int(e[0]), int(e[1])
            if a > b:
                a, b = b, a
            if b >= W:                        # touches an aux node
                if a != -1:                   # h -- aux gadget
                    flips.append(b - W)
                continue                      # aux--boundary: drop
            if a == -1 and b == self.obs:
                drain = True
                continue
            gap_keys.append((a, b))
        return flips, drain, gap_keys

    def _derived_weight(self, gap_keys):
        tot = 0
        iw = self.gap_iw
        for a, b in gap_keys:
            tot += iw[(b, -1) if a == -1 else (a, b)]
        return tot / self.twoC_gap

    # ------------------------------------------------------------------
    def _surgery(self, md_free, edges, cstar):
        """Free-order md surgery; returns (md, ok)."""
        parent = {}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        adj = {}
        used = []
        stubs = []
        for e in edges:
            a, b = int(e[0]), int(e[1])
            ei = len(used)
            used.append(False)
            adj.setdefault(a, []).append((b, ei))
            if b != a:
                adj.setdefault(b, []).append((a, ei))
            for x in (a, b):
                if x != -1 and x not in parent:
                    parent[x] = x
            if a == -1 or b == -1:
                stubs.append(a if a != -1 else b)
            else:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[ra] = rb

        def terminal_of(node):
            if node >= self.W_gap:
                return int(self.hidden[node - self.W_gap])
            if node == self.obs:
                return self.obs
            return -1

        comp_stubs = {}
        for s in stubs:
            comp_stubs.setdefault(find(s), []).append(s)
        rows = md_free.tolist()
        bnd_defs = [int(r[0]) if int(r[1]) == -1 else int(r[1])
                    for r in rows if -1 in (int(r[0]), int(r[1]))]
        comp_bdefs = {}
        for u in bnd_defs:
            comp_bdefs.setdefault(find(u), []).append(u)

        assign = {}
        for c, us in comp_bdefs.items():
            ss = comp_stubs.get(c, [])
            if len(us) == 1 and len(ss) == 1:
                assign[us[0]] = terminal_of(ss[0])
            else:
                for u in us:
                    term, ok = self._trace(adj, used, u)
                    if not ok:
                        return None, False
                    assign[u] = term
        out = []
        for r in rows:
            u, v = int(r[0]), int(r[1])
            if v != -1 and u != -1:
                out.append((u, v))
                continue
            if u == -1:
                u, v = v, u
            if u == self.obs and cstar != 1:
                return None, False     # obs defect dissolves via drain
            t = assign[u]
            if t == self.obs and cstar != 1:
                return None, False     # obs-dissolving merge case
            out.append((u, t))
        return np.array(out, dtype=np.int64).reshape(-1, 2), True

    def _trace(self, adj, used, u):
        """Follow the unique unused trail from defect u to its terminal."""
        cur = u
        prev = None
        for _ in range(1000000):
            un = [(o, ei) for (o, ei) in adj.get(cur, []) if not used[ei]]
            if len(un) != 1:
                return -2, False
            o, ei = un[0]
            used[ei] = True
            if o == -1:
                if cur >= self.W_gap:
                    return int(self.hidden[cur - self.W_gap]), True
                if cur == self.obs and prev is not None:
                    return self.obs, True
                return -1, True
            prev = cur
            cur = o
        return -2, False

    # ------------------------------------------------------------------
    def prep_rows(self, full_rows, hidden_zeroed=False):
        """Two-call replacement for the engine's prep_rows.

        full_rows: (n, base) bool detection events.
        Returns (det0s, w0s, aux) with aux a list of ShotTC.
        """
        eng = self.eng
        vis = full_rows if hidden_zeroed else full_rows.copy()
        if not hidden_zeroed:
            vis[:, self.hidden] = False
        n = vis.shape[0]
        frows = self.free_rows(vis)
        fm = eng.free_matcher
        gm = eng.gap_matcher

        det0s = vis.copy()
        w0s = np.zeros((n, 2))
        cstars = np.zeros(n, np.int64)
        aux = []
        for i in range(n):
            edges = fm.decode_to_edges_array(frows[i])
            md_free = fm.decode_to_matched_dets_array(frows[i])
            self.stats['free_solves'] += 2
            flips, drain, gap_keys = self._classify_edges(edges)
            det0s[i, self.hidden[flips]] ^= True
            cstar = int(drain)
            cstars[i] = cstar
            self.stats['drain'] += drain
            self.stats['flips'] += len(flips)
            self.stats['cstar1'] += cstar
            w0s[i, cstar] = self._derived_weight(gap_keys)
            md, ok = self._surgery(md_free, edges, cstar)
            aux.append(ShotTC(cstar, md, not ok, gap_keys))

        # one real decode per shot: det0 with obs forced to 1 - c*
        rows = np.zeros((n, self.W_gap), dtype=bool)
        rows[:, :det0s.shape[1]] = det0s
        rows[np.arange(n), self.obs] = (1 - cstars).astype(bool)
        _, w_other = gm.decode_batch(rows, return_weights=True)
        self.stats['real_solves'] += n
        w0s[np.arange(n), 1 - cstars] = w_other
        # md fallbacks: real decode of the derived-class record
        for i, a in enumerate(aux):
            if a.md_fallback:
                row = rows[i].copy()
                row[self.obs] = bool(a.cstar)
                a.md = gm.decode_to_matched_dets_array(row)
                self.stats['md_fallback'] += 1
                self.stats['real_solves'] += 1
        self.stats['shots'] += n
        return det0s, w0s, aux


def shared_root_md(eng, tc, det0, aux):
    """caliper_shared_root_tc without the search: the padded root row and
    root_md = (class-0, class-1) matched-dets arrays of the root completion,
    the derived class taken from stage A and the other class decoded."""
    row = np.zeros(tc.W_gap, dtype=bool)
    row[:det0.shape[0]] = det0
    other = 1 - aux.cstar
    row[tc.obs] = bool(other)
    md_other = eng.gap_matcher.decode_to_matched_dets_array(row)
    tc.stats['real_solves'] += 1
    row[tc.obs] = False
    root_md = (aux.md, md_other) if aux.cstar == 0 else (md_other, aux.md)
    return row, root_md
