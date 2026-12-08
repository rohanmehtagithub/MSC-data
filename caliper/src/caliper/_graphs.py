"""The two matching graphs Caliper decodes on, the distance table, and the
graph serialisation handed to the C++ stage A.

Construction (identical to the production PartialGapEngine):

* the circuit's detector error model, with every error that touches a
  post-selected detector folded into single-detector errors on the others
  (max 2 compressed errors, error size <= 3, <= 4 detection events);
* the logical observable becomes detector ``base`` (``obs``), so a decode
  with that detector forced off / on is the class-0 / class-1 decode;
* ``gap_matcher``: pymatching graph of that model, every isolated node
  padded with a weight-60 boundary edge;
* ``free_matcher``: the same edges, plus an EPS_W drain from ``obs`` to the
  boundary (class left free), plus for each hidden detector h_i the marked
  path ``h_i -- aux_i -- boundary`` (aux_i = W_gap + i, fault id i), so the
  decode's fault ids read out the most likely hidden completion.
"""
import hashlib
import struct
import warnings

import numpy as np
import pymatching
import stim

from ._dem import dem_with_compressed_detectors, dem_with_replaced_targets

EPS_W = 1e-4
PAD_W = 60.0


def is_postselected(coords) -> bool:
    """Coordinate convention of the cultivation circuits: a detector is
    post-selected when it has no coordinates or a 4th coordinate > 0; a
    detector with exactly 3 coordinates is not."""
    if len(coords) == 0:
        return True
    elif len(coords) == 3:
        return False
    elif coords[-1] > 0.0:
        return True
    return False


def default_postselected(circuit: stim.Circuit) -> np.ndarray:
    d2c = circuit.get_detector_coordinates()
    return np.array(sorted(d for d, c in d2c.items() if is_postselected(c)),
                    dtype=np.int64)


def default_hidden(circuit: stim.Circuit, postselected) -> np.ndarray:
    """The non-post-selected detectors at the largest time coordinate
    (coordinate index 2).  Only correct when every post-decision detector
    lies in that last layer; otherwise pass `hidden` explicitly."""
    d2c = circuit.get_detector_coordinates()
    ps = set(int(d) for d in postselected)
    rest = {d: c for d, c in d2c.items() if d not in ps}
    if not rest:
        raise ValueError('every detector is post-selected; nothing to hide')
    if any(len(c) < 3 for c in rest.values()):
        raise ValueError(
            'default hidden detectors need a time coordinate (index 2) on '
            'every detector that is not post-selected; pass `hidden`')
    tmax = max(c[2] for c in rest.values())
    return np.array(sorted(d for d, c in rest.items() if c[2] == tmax),
                    dtype=np.int64)


class Graphs:
    """The matching graphs of one circuit (duck-types the production engine:
    gap_matcher, free_matcher, hidden, base, W_gap, W_free, N, obs_det)."""

    def __init__(self, circuit: stim.Circuit, postselected, hidden):
        if circuit.num_observables != 1:
            raise ValueError('Caliper needs exactly one logical observable, '
                             f'got {circuit.num_observables}')
        nd = circuit.num_detectors
        self.ps_ids = np.array(sorted(set(int(d) for d in postselected)),
                               dtype=np.int64)
        self.hidden = np.asarray(hidden, dtype=np.int64)
        if self.hidden.ndim != 1:
            raise ValueError('hidden must be 1-D')
        if len(self.hidden) == 0:
            raise ValueError('hidden is empty')
        if np.any(np.diff(self.hidden) <= 0):
            raise ValueError('hidden detector ids must be strictly ascending')
        for name, ids in (('postselected', self.ps_ids),
                          ('hidden', self.hidden)):
            if len(ids) and (ids.min() < 0 or ids.max() >= nd):
                raise ValueError(f'{name} detector id out of range [0, {nd})')
        if len(np.intersect1d(self.ps_ids, self.hidden)):
            raise ValueError('a detector cannot be both post-selected and '
                             'hidden')
        self.num_obs = 1

        dem = circuit.detector_error_model()
        dem = dem_with_compressed_detectors(
            dem=dem,
            compressed_dets=frozenset(int(d) for d in self.ps_ids),
            max_compressed_errors=2,
            error_size_cutoff=3,
            detection_event_cutoff=4,
        )
        # With no post-selected detectors the model comes back unflattened;
        # a detector appended after a REPEAT block would then be shifted.
        # (Production always has post-selected detectors, and with them the
        # model is already flat, so this changes nothing there.)
        if len(self.ps_ids) == 0:
            dem = dem.flattened()
        # pin detector count so shot indexing always aligns
        self.base = max(dem.num_detectors, nd)
        dem.append('detector', (),
                   [stim.target_relative_detector_id(self.base - 1)])
        dem_obs2det = dem_with_replaced_targets(dem, {
            stim.target_logical_observable_id(0):
                stim.target_relative_detector_id(self.base)})
        self.num_dropped_mechanisms = sum(
            1 for inst in dem_obs2det.flattened() if inst.type == 'error'
            and sum(t.is_relative_detector_id()
                    for t in inst.targets_copy()) > 2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gm = pymatching.Matching.from_detector_error_model(dem_obs2det)
        self.W_gap = self.base + 1

        present = set()
        for u, v, _ in gm.edges():
            present.add(u)
            if v is not None:
                present.add(v)
        for d in range(self.W_gap):
            if d not in present:
                gm.add_boundary_edge(d, weight=PAD_W)
        self.gap_matcher = gm

        fm = pymatching.Matching()
        for u, v, a in gm.edges():
            w = float(a["weight"])
            if v is None:
                fm.add_boundary_edge(u, weight=w,
                                     merge_strategy="smallest-weight")
            else:
                fm.add_edge(u, v, weight=w, merge_strategy="smallest-weight")
        fm.add_boundary_edge(self.base, weight=EPS_W,
                             merge_strategy="smallest-weight")
        for i, hd in enumerate(self.hidden):
            aux = self.W_gap + i
            fm.add_edge(int(hd), aux, weight=EPS_W, fault_ids={i},
                        merge_strategy="disallow")
            fm.add_boundary_edge(aux, weight=EPS_W, merge_strategy="disallow")
        self.free_matcher = fm
        self.W_free = self.W_gap + len(self.hidden)

        # names the search uses
        self.N = self.W_gap
        self.obs_det = self.base

        for _u, _v, at in gm.edges():
            if not float(at['weight']) >= 0.0:
                raise ValueError(
                    'the matching graph has a negative or NaN edge weight '
                    '(an error with probability > 0.5); not supported')


def edge_hash(matcher) -> str:
    """First 16 hex digits of sha256 over the sorted (u, v, weight) edge
    list, boundary as -1 (the `graph_sha` of the production fixtures)."""
    rows = []
    for u, v, at in matcher.edges():
        rows.append((int(u), -1 if v is None else int(v),
                     float(at['weight'])))
    blob = '\n'.join(f'{u} {v} {w!r}' for u, v, w in sorted(rows))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def apsp(graphs: Graphs) -> np.ndarray:
    """All-pairs shortest-path table T, shape (N+1, N+1); index N is the
    boundary.  The production construction: symmetrised csr matrix over
    gap_matcher.edges(), scipy dijkstra."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    N = int(graphs.N)
    us, vs, ws = [], [], []
    for u, v, at in graphs.gap_matcher.edges():
        us.append(int(u))
        vs.append(N if v is None else int(v))
        ws.append(float(at['weight']))
    adj = csr_matrix((np.array(ws + ws), (us + vs, vs + us)),
                     shape=(N + 1, N + 1))
    return dijkstra(adj)


_MAGIC = b'CPPREPG1'


def graph_blob(matcher) -> bytes:
    """Serialise a pymatching.Matching for the C++ stage A (format in
    csrc/prep/graph_blob.h).  Edges are written in Matching.edges() order,
    which the loader replays, so the C++ graph is the same graph."""
    edges = matcher.edges()
    buf = bytearray()
    buf += _MAGIC
    bnd = sorted(int(b) for b in matcher.boundary)
    buf += struct.pack('<QQQ', matcher.num_nodes, matcher.num_fault_ids,
                       len(bnd))
    for b in bnd:
        buf += struct.pack('<Q', b)
    buf += struct.pack('<Q', len(edges))
    for u, v, at in edges:
        fids = sorted(int(f) for f in at['fault_ids'])
        p = float(at['error_probability'])
        buf += struct.pack('<qqddQ', int(u), -1 if v is None else int(v),
                           float(at['weight']), p, len(fids))
        for f in fids:
            buf += struct.pack('<Q', f)
    return bytes(buf)
