"""Caliper search and score, interpreted reference path.

This is the production search (stage B) and score (stage C) of the Caliper
post-selection rule, copied from the frozen production module with only
the compiled per-shot region (``compiled=True``, the numba ``v4_*``
kernels) removed; that region is replaced in this package by the C++ port in
``caliper._core``.  Everything here runs unchanged: the walk/chain numba
kernels, the exact single-flip solver (``exact_flips=True``), the tier
policies, the escalation policy and every tolerance.  ``caliper._api``
calls ``IncrementalGap(..., exact_flips=True).run(det0, w0, root_md)`` for
every shot the C++ search declines (its bail contract), so a shot's
(t*, R) does not depend on which path scored it.

Kernels are compiled with ``cache=False``: nothing is written to disk.  The
recursive kernels (_exact_f, _pairwise_sum) must never be disk-cached
(reloading a cached recursive dispatcher segfaults on numba 0.59/0.60).

Production configuration = the defaults: warm_cap=0, track_cap=5, K=12,
max_depth=5, max_rounds=14, tol_steps=6, slack_t=slack_g=2.5, margin=5.0,
TOL=1e-4.

Guarantees: every stored per-completion class weight is a feasible upper
bound, so the reported t* >= true t* structurally.  Empty-class records
(zero defects in one decode class) are handled exactly in _scan: a single
added token can only boundary-match, so L=U=w_base+dHB with no
approximation.

FASTMATH: FM = {nnan, nsz, contract, arcp, reassoc} is applied only to
kernels that do elementwise adds and min-reductions, which are bit-stable
under reassociation.  NaNs are structurally excluded: -inf never arises
(unpaired tokens are boundary-matched hence have finite dBv), so inf +
finite and inf + inf are the only extended cases.

Usage:
    ig = IncrementalGap(eng, T, exact_flips=True)
    tstar, R, seen = ig.run(det0, w0, root_md=(md0, md1))
    # eng: .N (boundary index), .obs_det, .hidden, .gap_matcher
    # T:   (N+1, N+1) all-pairs shortest-path table
    # det0: ML-completed record (N,) bool; w0: both-class weights of det0
    # root_md: the class-0 / class-1 matched-dets arrays of det0
"""
import heapq

import numpy as np
from numba import njit


INF = np.inf

# fastmath subset: allows SIMD min-reductions; keeps inf semantics ('ninf'
# unset).  NaNs are structurally excluded: -inf never arises (unpaired
# tokens are boundary-matched hence have finite dBv), so inf + finite and
# inf + inf are the only extended cases.
FM = {'nnan', 'nsz', 'contract', 'arcp', 'reassoc'}


@njit(cache=False, fastmath=FM)
def walk0(base_cost, dBv, wm, pj, paired, K, allow_abort):
    """P=0 Bellman walk. Returns (phi, eta0, conv, drop)."""
    n = base_cost.shape[0]
    phi = dBv.copy()
    phin = np.empty(n)
    eta = np.empty(n)
    drop = np.zeros(n)
    dnew = np.empty(n)
    conv = False
    for sweep in range(K):
        for j in range(n):
            if paired[j]:
                eta[j] = phi[pj[j]] - wm[j]
            else:
                eta[j] = -wm[j]
        for x in range(n):
            bc = base_cost[x]
            b0 = dBv[x]
            b1 = INF
            b2 = INF
            b3 = INF
            j = 0
            while j + 3 < n:
                v0 = bc[j] + eta[j]
                v1 = bc[j + 1] + eta[j + 1]
                v2 = bc[j + 2] + eta[j + 2]
                v3 = bc[j + 3] + eta[j + 3]
                if v0 < b0:
                    b0 = v0
                if v1 < b1:
                    b1 = v1
                if v2 < b2:
                    b2 = v2
                if v3 < b3:
                    b3 = v3
                j += 4
            while j < n:
                v = bc[j] + eta[j]
                if v < b0:
                    b0 = v
                j += 1
            if b1 < b0:
                b0 = b1
            if b2 < b0:
                b0 = b2
            if b3 < b0:
                b0 = b3
            phin[x] = b0
        same = True
        for x in range(n):
            if phin[x] != phi[x]:
                same = False
                break
        if same:
            conv = True
            break
        mx_new = -INF
        for x in range(n):
            dnew[x] = phi[x] - phin[x]
            if dnew[x] > mx_new:
                mx_new = dnew[x]
            phi[x] = phin[x]
        if allow_abort and sweep >= 6 and mx_new > 0.5:
            mx_old = -INF
            for x in range(n):
                if drop[x] > mx_old:
                    mx_old = drop[x]
            if abs(mx_new - mx_old) < 1e-9:
                for x in range(n):
                    drop[x] = dnew[x]
                break
        for x in range(n):
            drop[x] = dnew[x]
    eta0 = np.empty(n)
    for j in range(n):
        if paired[j]:
            eta0[j] = phi[pj[j]] - wm[j]
        else:
            eta0[j] = -wm[j]
    return phi, eta0, conv, drop


@njit(cache=False, fastmath=FM)
def walk_masked(base_cost, dBv, wm, pj, paired, bit, P, K):
    """Masked (use-once tracked pairs) walk. Returns (phi(n,nm), eta0, conv,
    drop).

    Solved top-down over the mask cube (decreasing popcount): a mask level
    only reads levels with more bits set (fixed) plus itself.  Each level
    starts from a one-bit-up level's values (>= its own fixpoint: blocking
    more pairs only raises walk values) and Jacobi-iterates monotonically
    downward, <= K sweeps.  Any fixpoint reached from above underestimates
    every terminating walk, hence every simple chain, so the L-bound stays
    sound; at convergence this equals the all-mask Jacobi fixpoint."""
    n = base_cost.shape[0]
    nm = 1 << P
    phi = np.empty((nm, n))
    eta_row = np.empty(n)
    phin = np.empty(n)
    drop = np.zeros(n)
    conv = True
    pc = np.empty(nm, np.int64)
    for m in range(nm):
        c = 0
        for b in range(P):
            if (m >> b) & 1:
                c += 1
        pc[m] = c
    order = np.empty(nm, np.int64)
    k = 0
    for c in range(P, -1, -1):
        for m in range(nm):
            if pc[m] == c:
                order[k] = m
                k += 1
    for oi in range(nm):
        msk = order[oi]
        if msk == nm - 1:
            for x in range(n):
                phi[msk, x] = dBv[x]
        else:
            up = msk
            for b in range(P):
                if ((msk >> b) & 1) == 0:
                    up = msk | (1 << b)
                    break
            for x in range(n):
                phi[msk, x] = phi[up, x]
        pm = phi[msk]
        lvl_conv = False
        for _sweep in range(K):
            for j in range(n):
                bj = bit[j]
                if bj >= 0 and ((msk >> bj) & 1) == 1:
                    eta_row[j] = INF
                elif paired[j]:
                    bv = (1 << bj) if bj >= 0 else 0
                    if bv:
                        eta_row[j] = phi[msk | bv, pj[j]] - wm[j]
                    else:
                        eta_row[j] = pm[pj[j]] - wm[j]
                else:
                    eta_row[j] = -wm[j]
            changed = False
            for x in range(n):
                bc = base_cost[x]
                b0 = dBv[x]
                b1 = INF
                b2 = INF
                b3 = INF
                j = 0
                while j + 3 < n:
                    v0 = bc[j] + eta_row[j]
                    v1 = bc[j + 1] + eta_row[j + 1]
                    v2 = bc[j + 2] + eta_row[j + 2]
                    v3 = bc[j + 3] + eta_row[j + 3]
                    if v0 < b0:
                        b0 = v0
                    if v1 < b1:
                        b1 = v1
                    if v2 < b2:
                        b2 = v2
                    if v3 < b3:
                        b3 = v3
                    j += 4
                while j < n:
                    v = bc[j] + eta_row[j]
                    if v < b0:
                        b0 = v
                    j += 1
                if b1 < b0:
                    b0 = b1
                if b2 < b0:
                    b0 = b2
                if b3 < b0:
                    b0 = b3
                phin[x] = b0
                if b0 != pm[x]:
                    changed = True
            if not changed:
                lvl_conv = True
                break
            if msk == 0:
                for x in range(n):
                    drop[x] = pm[x] - phin[x]
            for x in range(n):
                pm[x] = phin[x]
        if not lvl_conv:
            conv = False
    eta0 = np.empty(n)
    for j in range(n):
        if paired[j]:
            bj = bit[j]
            fm = (1 << bj) if bj >= 0 else 0
            eta0[j] = phi[fm, pj[j]] - wm[j]
        else:
            eta0[j] = -wm[j]
    phiT = np.empty((n, nm))
    for x in range(n):
        for msk in range(nm):
            phiT[x, msk] = phi[msk, x]
    return phiT, eta0, conv, drop


@njit(cache=False, fastmath=FM)
def pointer_column(A, wm, dBv, paired, partner, pj, phi, bit, mask, eps):
    """Walk-argmin pointer column for one mask (-1 = boundary)."""
    n = A.shape[0]
    eta = np.empty(n)
    for j in range(n):
        bj = bit[j]
        if bj >= 0 and ((mask >> bj) & 1) == 1:
            eta[j] = INF
        elif paired[j]:
            cm = mask | ((1 << bj) if bj >= 0 else 0)
            eta[j] = phi[pj[j], cm] - wm[j]
        else:
            eta[j] = -wm[j]
    nxt = np.empty(n, np.int64)
    for x in range(n):
        best = INF
        am = 0
        for j in range(n):
            if j == x:
                continue
            if paired[x] and j == partner[x]:
                continue
            v = A[x, j] + eta[j]
            if v < best:
                best = v
                am = j
        if dBv[x] <= best + eps:
            nxt[x] = -1
        else:
            nxt[x] = am
    return nxt


@njit(cache=False)
def nonsimple_fast(nxt, pid, partner):
    """tracked==[] fast path: lockstep chain walk, first revisited pids
    (ascending, up to 3). Returns int64 array."""
    n = nxt.shape[0]
    out = np.empty(3, np.int64)
    if n == 0:
        return out[:0]
    cur = np.arange(n)
    alive = np.ones(n, np.bool_)
    hist = np.full((16, n), -1, np.int64)
    pd = np.empty(n, np.int64)
    for t in range(16):
        any_alive = False
        for x in range(n):
            if alive[x]:
                j = nxt[cur[x]]
                if j < 0:
                    alive[x] = False
                else:
                    any_alive = True
        if not any_alive:
            return out[:0]
        for x in range(n):
            if alive[x]:
                pd[x] = pid[nxt[cur[x]]]
            else:
                pd[x] = -1
        if t:
            # collect pids revisited in-chain, ascending unique, up to 3
            nrev = 0
            revvals = np.empty(n, np.int64)
            for x in range(n):
                if alive[x]:
                    for s in range(t):
                        if hist[s, x] == pd[x]:
                            revvals[nrev] = pd[x]
                            nrev += 1
                            break
            if nrev:
                revvals = np.sort(revvals[:nrev])
                cnt = 0
                last = np.int64(-1)
                for i in range(nrev):
                    if revvals[i] != last:
                        out[cnt] = revvals[i]
                        last = revvals[i]
                        cnt += 1
                        if cnt >= 3:
                            break
                return out[:cnt]
        for x in range(n):
            hist[t, x] = pd[x]
        for x in range(n):
            if alive[x]:
                p = partner[nxt[cur[x]]]
                if p < 0:
                    alive[x] = False
                else:
                    cur[x] = p
    return out[:0]


@njit(cache=False)
def nonsimple_tracked(A, wm, dBv, paired, partner, pj, phi, bit, pid,
                      tracked_pid):
    """tracked>0 path: per-token scalar chains with on-demand mask columns.
    Returns up to 3 new non-simple pids (discovery order)."""
    n = A.shape[0]
    P = 0
    for j in range(n):
        if bit[j] + 1 > P:
            P = bit[j] + 1
    nm = 1 << P
    cache = np.empty((nm, n), np.int64)
    have = np.zeros(nm, np.bool_)
    found = np.empty(3, np.int64)
    nf = 0
    tp = np.empty(len(tracked_pid) + 3, np.int64)
    ntp = 0
    for v in tracked_pid:
        tp[ntp] = v
        ntp += 1
    seen = np.empty(20, np.int64)
    for x0 in range(n):
        x = x0
        mask = 0
        ns = 0
        for _ in range(16):
            if not have[mask]:
                cache[mask] = pointer_column(A, wm, dBv, paired, partner,
                                             pj, phi, bit, mask, 1e-12)
                have[mask] = True
            j = cache[mask, x]
            if j < 0:
                break
            pdv = pid[j]
            rep = False
            for s in range(ns):
                if seen[s] == pdv:
                    rep = True
                    break
            if rep:
                intp = False
                for s in range(ntp):
                    if tp[s] == pdv:
                        intp = True
                        break
                if not intp:
                    found[nf] = pdv
                    nf += 1
                    tp[ntp] = pdv
                    ntp += 1
                break
            seen[ns] = pdv
            ns += 1
            b = bit[j]
            if b >= 0:
                mask |= 1 << b
            p = partner[j]
            if p < 0:
                break
            x = p
        if nf >= 3:
            break
    return found[:nf]


@njit(cache=False)
def find_pump_pairs(A, eta, dBv, paired, partner, pid, wm, drop, tracked_pid):
    """Pump-participant pair detection (faithful port). Returns found pids."""
    n = A.shape[0]
    cost = np.empty((n, n))
    for x in range(n):
        for j in range(n):
            cost[x, j] = A[x, j] + eta[j]
        cost[x, x] = INF
        if paired[x]:
            cost[x, partner[x]] = INF
    val = np.empty(n)
    for x in range(n):
        best = dBv[x]
        for j in range(n):
            if cost[x, j] < best:
                best = cost[x, j]
        val[x] = best
    found = np.empty(8, np.int64)
    nf = 0
    tp = np.empty(len(tracked_pid) + 8, np.int64)
    ntp = 0
    for v in tracked_pid:
        tp[ntp] = v
        ntp += 1
    # starts: argsort(-drop)[:4] + argsort(val)[:2]
    o1 = np.argsort(-drop)
    o2 = np.argsort(val)
    ns = min(4, n) + min(2, n)
    starts = np.empty(ns, np.int64)
    k = 0
    for i in range(min(4, n)):
        starts[k] = o1[i]
        k += 1
    for i in range(min(2, n)):
        starts[k] = o2[i]
        k += 1
    seen = np.empty(n + 1, np.int64)
    for si in range(ns):
        if nf >= 4:
            break
        x0 = starts[si]
        x = x0
        nseen = 0
        heavy_w = -1.0
        heavy_pid = np.int64(-1)
        repeat = False
        for _ in range(n):
            # argmin of static row
            best = INF
            j = 0
            for jj in range(n):
                if cost[x, jj] < best:
                    best = cost[x, jj]
                    j = jj
            if dBv[x] <= best:
                break
            pdv = pid[j]
            rep = False
            for s in range(nseen):
                if seen[s] == pdv:
                    rep = True
                    break
            if rep:
                intp = False
                for s in range(ntp):
                    if tp[s] == pdv:
                        intp = True
                        break
                if not intp:
                    found[nf] = pdv
                    nf += 1
                    tp[ntp] = pdv
                    ntp += 1
                repeat = True
                break
            seen[nseen] = pdv
            nseen += 1
            p = partner[j]
            if p >= 0 and wm[j] > heavy_w:
                heavy_w = wm[j]
                heavy_pid = pdv
            if p < 0:
                break
            x = p
        if (not repeat) and drop[x0] > 1e-9 and heavy_pid >= 0:
            intp = False
            for s in range(ntp):
                if tp[s] == heavy_pid:
                    intp = True
                    break
            if not intp:
                found[nf] = heavy_pid
                nf += 1
                tp[ntp] = heavy_pid
                ntp += 1
    return found[:nf]


@njit(cache=False)
def token_chain(A, wm, dBv, pid, partner, bit, paired, pj, phi,
                nxt_cache, have, val, x, mask, used0):
    """Follow walk-argmin pointers from token x with pair id used0 already
    used. Returns (value, certified). Fills nxt_cache/have on demand."""
    n = A.shape[0]
    used = np.empty(20, np.int64)
    used[0] = used0
    nu = 1
    bail = val + dBv[x]
    steps = min(n + 1, 16)
    for _ in range(steps):
        if not have[mask]:
            nxt_cache[mask] = pointer_column(A, wm, dBv, paired, partner,
                                             pj, phi, bit, mask, 1e-12)
            have[mask] = True
        j = nxt_cache[mask, x]
        if j < 0:
            return val + dBv[x], True
        pdv = pid[j]
        for s in range(nu):
            if used[s] == pdv:
                return bail, False
        val += A[x, j] - wm[j]
        used[nu] = pdv
        nu += 1
        b = bit[j]
        if b >= 0:
            mask |= 1 << b
        p = partner[j]
        if p < 0:
            return val, True
        nb = val + dBv[p]
        if nb < bail:
            bail = nb
        x = p
    return bail, False


@njit(cache=False)
def token_chain_rec(A, wm, dBv, pid, partner, bit, paired, pj, phi,
                    nxt_cache, have, val, x, mask, used0):
    """token_chain + recording. Returns (value, cert, entries, nent, term)
    where entries = tokens j entered from x onward; term=0: chain ended with
    final token matched to boundary; term=1: last entry j was unpaired
    (boundary-matched) and absorbs the chain."""
    n = A.shape[0]
    used = np.empty(20, np.int64)
    used[0] = used0
    nu = 1
    rec = np.empty(20, np.int64)
    nrec = 0
    bail = val + dBv[x]
    steps = min(n + 1, 16)
    for _ in range(steps):
        if not have[mask]:
            nxt_cache[mask] = pointer_column(A, wm, dBv, paired, partner,
                                             pj, phi, bit, mask, 1e-12)
            have[mask] = True
        j = nxt_cache[mask, x]
        if j < 0:
            return val + dBv[x], True, rec, nrec, 0
        pdv = pid[j]
        for s in range(nu):
            if used[s] == pdv:
                return bail, False, rec, 0, 0
        val += A[x, j] - wm[j]
        used[nu] = pdv
        nu += 1
        rec[nrec] = j
        nrec += 1
        b = bit[j]
        if b >= 0:
            mask |= 1 << b
        p = partner[j]
        if p < 0:
            return val, True, rec, nrec, 1
        nb = val + dBv[p]
        if nb < bail:
            bail = nb
        x = p
    return bail, False, rec, 0, 0


@njit(cache=False)
def greedy_value(A, wm, dBv, pid, partner, nxtL, start_cost, j, forb0):
    """Greedy feasible chain from entry j (upper bound); forb0 = forbidden
    pair id (-1 = none)."""
    n = A.shape[0]
    used = np.empty(n + 2, np.int64)
    nu = 0
    if forb0 >= 0:
        used[0] = forb0
        nu = 1
    val = start_cost
    best = INF
    for _ in range(n + 1):
        p = partner[j]
        pdv = pid[j]
        hit = False
        for s in range(nu):
            if used[s] == pdv:
                hit = True
                break
        if hit:
            break
        used[nu] = pdv
        nu += 1
        val -= wm[j]
        if p < 0:
            return min(best, val)
        nb = val + dBv[p]
        if nb < best:
            best = nb
        j = nxtL[p]
        if j < 0:
            return best
        val += A[p, j]
    return best


@njit(cache=False)
def ctx_build(T, BND, D, partner):
    """Fused RCtx table construction: one pass over the APSP table builds
    A (pairwise costs), base_cost (A with self/partner entries blocked),
    dBv (boundary distances), wm (own-pair weight), eta3 (exact depth-1
    U-side values), pj (partner-or-self), pid (pair id).  Values are
    element-for-element identical to the v1 numpy construction.

    Deliberately compiled WITHOUT fastmath: the kernel is gathers/copies
    plus one add per element (no reductions to vectorize), and fastmath's
    'nsz' would fold `-wm + 0.0 -> -wm`, flipping the sign of a zero in
    eta3 for zero-weight unpaired tokens (strict IEEE matches v1 numpy
    exactly, including signed zeros)."""
    n = D.shape[0]
    A = np.empty((n, n))
    base_cost = np.empty((n, n))
    dBv = np.empty(n)
    wm = np.empty(n)
    eta3 = np.empty(n)
    pj = np.empty(n, np.int64)
    pid = np.empty(n, np.int64)
    for i in range(n):
        Ti = T[D[i]]
        Ai = A[i]
        Bi = base_cost[i]
        for j in range(n):
            v = Ti[D[j]]
            Ai[j] = v
            Bi[j] = v
        dBv[i] = Ti[BND]
    for i in range(n):
        p = partner[i]
        base_cost[i, i] = INF
        if p >= 0:
            pj[i] = p
            wm[i] = A[i, p]
            pid[i] = i if i < p else p
            base_cost[i, p] = INF
        else:
            pj[i] = i
            wm[i] = dBv[i]
            pid[i] = i
    for i in range(n):
        p = partner[i]
        if p >= 0:
            eta3[i] = -wm[i] + dBv[p]
        else:
            eta3[i] = -wm[i] + 0.0
    return A, base_cost, dBv, wm, eta3, pj, pid


@njit(cache=False, fastmath=FM)
def scan_bounds(THid, off_idx, D, dHB, etaL, eta3, w_base, conv, m, L, U,
                dH):
    """Fused per-flip bound construction for one class: for each off hidden
    row i, gather dH[i, :] = THid[i, D] and compute
        l_i = min(dHB_i, min_j dH_ij + etaL_j)   (walk L-side)
        u_i = min(dHB_i, min_j dH_ij + eta3_j)   (depth-1 U-side)
    writing L[i, m] = w_base + l_i, U[i, m] = w_base + u_i.  Non-converged
    contexts get the trivial always-valid bound l_i = -dHB_i (v1 semantics).
    n == 0 (empty class record): an added token can only boundary-match, so
    L = U = w_base + dHB exactly.  Each result is a single add plus an exact
    min-reduction, so values are bitwise-identical to the v1 numpy path."""
    Ho = off_idx.shape[0]
    n = D.shape[0]
    if n == 0:
        for ii in range(Ho):
            i = off_idx[ii]
            v = w_base + dHB[ii]
            L[i, m] = v
            U[i, m] = v
        return
    for ii in range(Ho):
        i = off_idx[ii]
        Ti = THid[i]
        row = dH[ii]
        bnd = dHB[ii]
        lo = bnd
        uo = bnd
        for j in range(n):
            d = Ti[D[j]]
            row[j] = d
            vl = d + etaL[j]
            vu = d + eta3[j]
            if vl < lo:
                lo = vl
            if vu < uo:
                uo = vu
        if not conv:
            # trivial always-valid bound: adding a defect saves at most
            # its own boundary distance (w(D u {h}) >= w(D) - T(h,b))
            lo = -bnd
        L[i, m] = w_base + lo
        U[i, m] = w_base + uo


@njit(cache=False, fastmath=FM)
def scan_bounds_pre(THid, off_idx, Dlast, dHB, etaL, eta3, w_base, conv, m,
                    L, U, dH):
    """scan_bounds for a class whose dH columns [: n-1] are already filled
    (bitwise copies of the sibling class's gathers -- the same THid
    entries); gathers only the appended obs column Dlast into dH[:, n-1].
    Per-element operations and order identical to scan_bounds."""
    Ho = off_idx.shape[0]
    n = dH.shape[1]
    for ii in range(Ho):
        i = off_idx[ii]
        row = dH[ii]
        bnd = dHB[ii]
        lo = bnd
        uo = bnd
        for j in range(n - 1):
            d = row[j]
            vl = d + etaL[j]
            vu = d + eta3[j]
            if vl < lo:
                lo = vl
            if vu < uo:
                uo = vu
        d = THid[i, Dlast]
        row[n - 1] = d
        vl = d + etaL[n - 1]
        vu = d + eta3[n - 1]
        if vl < lo:
            lo = vl
        if vu < uo:
            uo = vu
        if not conv:
            # trivial always-valid bound (same as scan_bounds)
            lo = -bnd
        L[i, m] = w_base + lo
        U[i, m] = w_base + uo


@njit(cache=False)
def ctx_build_sibling(T, BND, D, partner, A0, dBv0):
    """ctx_build for D == append(D0, obs) given the sibling class's tables
    A0/dBv0 (built by ctx_build from the same T rows): copies the shared
    (n-1)^2 block and gathers only the new last row/column; partner (and
    everything derived from it) is this class's own.  Element-for-element
    identical to ctx_build(T, BND, D, partner).  Strict IEEE (no fastmath)
    for the same eta3 signed-zero reason as ctx_build."""
    n = D.shape[0]
    n0 = n - 1
    A = np.empty((n, n))
    base_cost = np.empty((n, n))
    dBv = np.empty(n)
    wm = np.empty(n)
    eta3 = np.empty(n)
    pj = np.empty(n, np.int64)
    pid = np.empty(n, np.int64)
    dn = D[n0]
    for i in range(n0):
        Ai = A[i]
        Bi = base_cost[i]
        A0i = A0[i]
        for j in range(n0):
            v = A0i[j]
            Ai[j] = v
            Bi[j] = v
        v = T[D[i], dn]
        Ai[n0] = v
        Bi[n0] = v
        dBv[i] = dBv0[i]
    Tn = T[dn]
    for j in range(n):
        v = Tn[D[j]]
        A[n0, j] = v
        base_cost[n0, j] = v
    dBv[n0] = Tn[BND]
    for i in range(n):
        p = partner[i]
        base_cost[i, i] = INF
        if p >= 0:
            pj[i] = p
            wm[i] = A[i, p]
            pid[i] = i if i < p else p
            base_cost[i, p] = INF
        else:
            pj[i] = i
            wm[i] = dBv[i]
            pid[i] = i
    for i in range(n):
        p = partner[i]
        if p >= 0:
            eta3[i] = -wm[i] + dBv[p]
        else:
            eta3[i] = -wm[i] + 0.0
    return A, base_cost, dBv, wm, eta3, pj, pid


# ---------------------------------------------------------------------------
# exact_flips kernels (opt-in exact single-flip mode; see header).
# ---------------------------------------------------------------------------

_XMULT = np.uint64(0x9E3779B97F4A7C15)


# strict IEEE (no fastmath): exact_chain_extract re-derives argmin chains
# by bitwise equality against these values, so both kernels must compile
# the identical float expressions identically.  cache=False: recursive
# dispatcher (same numba on-disk cache unsoundness as _pairwise_sum).
@njit(cache=False)
def _exact_f(A, wm, dBv, partner, bitp, bitL, phiM, x, S, mtr, mk, mv, cnt,
             cap):
    """Exact chain value f(x, S): min over simple alternating chains
    continuing from token x with pair-bit set S already consumed (S always
    contains x's own pair bit):
        f(x, S) = min(dBv[x],
                      min_{j unpaired, j != x}        A[x,j] - wm[j],
                      min_{j paired, bitp[j] not in S}
                          A[x,j] - wm[j] + f(partner[j], S | bit_j))
    by memoized best-first DFS pruned by the context's converged walk
    state: phiM[token, mtr] with mtr the tracked-pair projection of S
    (admissible: a fixpoint reached from above underestimates every
    simple chain, per walk_masked; mask-free contexts read the single
    column).  Every candidate is a feasible move, so the value is
    realized by an explicit feasible chain regardless of the prune.
    memo: open addressing, key = (S << 6) | x (caller enforces n < 64
    and < 58 pair bits; key 0 cannot occur since S is nonempty).
    Returns INF on state-budget overflow -- a legitimate INF value
    (unreachable boundary) aborts the same way; both are benign, the
    caller then keeps the existing bounds path for the context."""
    key = (np.uint64(S) << np.uint64(6)) | np.uint64(x)
    nslot = mk.shape[0]
    msk_u = np.uint64(nslot - 1)
    h = key * _XMULT
    h ^= h >> np.uint64(29)
    slot = np.int64(h & msk_u)
    while True:
        kv = mk[slot]
        if kv == key:
            return mv[slot]
        if kv == np.uint64(0):
            break
        slot = (slot + 1) & (nslot - 1)
    n = wm.shape[0]
    best = dBv[x]
    cl = np.empty(n)
    cj = np.empty(n, np.int64)
    nc = 0
    for j in range(n):
        if j == x:
            continue
        b = bitp[j]
        if b >= 0:
            if (S >> b) & 1:
                continue
            tb = bitL[j]
            if tb >= 0:
                mt2 = mtr | (1 << tb)
            else:
                mt2 = mtr
            lb = A[x, j] - wm[j] + phiM[partner[j], mt2]
            # stable insertion (ties keep ascending j, as the prototype)
            p = nc
            while p > 0 and cl[p - 1] > lb:
                cl[p] = cl[p - 1]
                cj[p] = cj[p - 1]
                p -= 1
            cl[p] = lb
            cj[p] = j
            nc += 1
        else:
            v = A[x, j] - wm[j]
            if v < best:
                best = v
    for c in range(nc):
        if cl[c] >= best:
            break
        j = cj[c]
        tb = bitL[j]
        if tb >= 0:
            mt2 = mtr | (1 << tb)
        else:
            mt2 = mtr
        sub = _exact_f(A, wm, dBv, partner, bitp, bitL, phiM, partner[j],
                       S | (1 << bitp[j]), mt2, mk, mv, cnt, cap)
        if sub == INF:
            return INF
        v = A[x, j] - wm[j] + sub
        if v < best:
            best = v
    if cnt[0] >= cap:
        return INF
    # re-probe: recursive calls may have taken the empty slot found above
    slot = np.int64(h & msk_u)
    while mk[slot] != np.uint64(0):
        slot = (slot + 1) & (nslot - 1)
    mk[slot] = key
    mv[slot] = best
    cnt[0] += 1
    return best


@njit(cache=False)      # calls the uncacheable recursive _exact_f
def exact_g0_kernel(A, wm, dBv, partner, bitp, bitL, phiM, mk, mv, cnt, cap,
                    g0):
    """Exact root entry values g0[j] (the exact replacement for both etaL
    and eta3): -wm[j] for unpaired j, else -wm[j] + f(partner[j],
    {bit_j}).  Returns 0, or 1 on solver abort (see _exact_f)."""
    n = wm.shape[0]
    for j in range(n):
        p = partner[j]
        if p < 0:
            g0[j] = -wm[j]
        else:
            b = bitp[j]
            tb = bitL[j]
            if tb >= 0:
                mt0 = 1 << tb
            else:
                mt0 = 0
            f = _exact_f(A, wm, dBv, partner, bitp, bitL, phiM, p,
                         np.int64(1) << b, mt0, mk, mv, cnt, cap)
            if f == INF:
                return 1
            g0[j] = -wm[j] + f
    return 0


@njit(cache=False)
def _memo_get(mk, mv, key):
    nslot = mk.shape[0]
    h = key * _XMULT
    h ^= h >> np.uint64(29)
    slot = np.int64(h & np.uint64(nslot - 1))
    while True:
        kv = mk[slot]
        if kv == key:
            return True, mv[slot]
        if kv == np.uint64(0):
            return False, 0.0
        slot = (slot + 1) & (nslot - 1)


@njit(cache=False)
def exact_chain_extract(A, wm, dBv, partner, bitp, mk, mv, x, S, ent):
    """Re-derive an argmin chain of the solved f(x, S) from the DFS memo
    by bitwise equality (same strict-IEEE expressions as _exact_f; a
    candidate whose successor state is absent was pruned with value >=
    f, so a present candidate always matches).  Fills ent with the
    entered tokens; returns (nent, term, ok) with token_chain_rec's term
    convention (0: chain ends boundary-matched; 1: last entry is
    unpaired and absorbs the chain)."""
    n = wm.shape[0]
    nent = 0
    for _ in range(n + 1):
        key = (np.uint64(S) << np.uint64(6)) | np.uint64(x)
        found, fval = _memo_get(mk, mv, key)
        if not found:
            return nent, 0, False
        if fval == dBv[x]:
            return nent, 0, True
        moved = False
        for j in range(n):
            if j == x:
                continue
            b = bitp[j]
            if b < 0:
                if A[x, j] - wm[j] == fval:
                    ent[nent] = j
                    nent += 1
                    return nent, 1, True
            elif ((S >> b) & 1) == 0:
                k2 = (np.uint64(S | (1 << b)) << np.uint64(6)) \
                    | np.uint64(partner[j])
                f2ok, f2 = _memo_get(mk, mv, k2)
                if f2ok and A[x, j] - wm[j] + f2 == fval:
                    ent[nent] = j
                    nent += 1
                    S |= 1 << b
                    x = partner[j]
                    moved = True
                    break
        if not moved:
            return nent, 0, False
    return nent, 0, False


@njit(cache=False, fastmath=FM)
def exact_add_values(off_idx, dHB, dH, g0, w_base, m, L, U):
    """Exact addition-flip values for one class: for each off hidden row,
        v = w_base + min(dHB_i, min_j dH[i, j] + g0[j])
    written to BOTH bounds (L = U = exact; the value is realized by the
    boundary match or by the g0 argmin chain entered at j).  Same FM
    class as scan_bounds: independent adds + an exact min-reduction."""
    Ho = off_idx.shape[0]
    n = g0.shape[0]
    for ii in range(Ho):
        i = off_idx[ii]
        row = dH[ii]
        best = dHB[ii]
        for j in range(n):
            v = row[j] + g0[j]
            if v < best:
                best = v
        val = w_base + best
        L[i, m] = val
        U[i, m] = val


# cache=False: numba's on-disk cache is unsound for recursive functions
# (reloading a cached recursive dispatcher segfaults on first call --
# verified on numba 0.60); compile fresh per process instead
@njit(cache=False)
def _pairwise_sum(a, lo, n):
    """numpy pairwise summation replica (blocksize 128, 8-way unroll)."""
    if n < 8:
        s = 0.0
        for i in range(n):
            s += a[lo + i]
        return s
    if n <= 128:
        r0 = a[lo]
        r1 = a[lo + 1]
        r2 = a[lo + 2]
        r3 = a[lo + 3]
        r4 = a[lo + 4]
        r5 = a[lo + 5]
        r6 = a[lo + 6]
        r7 = a[lo + 7]
        i = 8
        while i < n - (n % 8):
            r0 += a[lo + i]
            r1 += a[lo + i + 1]
            r2 += a[lo + i + 2]
            r3 += a[lo + i + 3]
            r4 += a[lo + i + 4]
            r5 += a[lo + i + 5]
            r6 += a[lo + i + 6]
            r7 += a[lo + i + 7]
            i += 8
        res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
        while i < n:
            res += a[lo + i]
            i += 1
        return res
    n2 = n // 2
    n2 -= n2 % 8
    return _pairwise_sum(a, lo, n2) + _pairwise_sum(a, lo + n2, n - n2)


@njit(cache=False)      # calls the uncacheable recursive _pairwise_sum
def pair_weight(md, T, BND):
    """Bitwise replica of
    np.where(md[:, 1] == -1, T[md[:, 0], BND],
             T[md[:, 0], np.maximum(md[:, 1], 0)]).sum()"""
    n = md.shape[0]
    vals = np.empty(n)
    for i in range(n):
        b = md[i, 1]
        vals[i] = T[md[i, 0], BND] if b == -1 else \
            T[md[i, 0], b if b > 0 else 0]
    return _pairwise_sum(vals, 0, n)


@njit(cache=False)
def epilogue_kernel(w0a, w1a):
    """Bitwise replica of the v2 run() epilogue given the two seen-table
    weight columns: vs-sort of a 2-vector = (min, max) per row; the two
    logaddexp chains replayed in np.logaddexp.reduce order (logF: max
    column in row order; logT: C-order ravel = w0[0], w1[0], w0[1], ...
    interleaved).  Returns (tstar, R)."""
    n = w0a.shape[0]
    hi = np.empty(n)
    tstar = INF
    for i in range(n):
        a = w0a[i]
        b = w1a[i]
        h = a if a >= b else b
        hi[i] = h
        if h < tstar:
            tstar = h
    acc = -hi[0]
    for i in range(1, n):
        acc = np.logaddexp(acc, -hi[i])
    logF = acc
    accT = -w0a[0]
    accT = np.logaddexp(accT, -w1a[0])
    for i in range(1, n):
        accT = np.logaddexp(accT, -w0a[i])
        accT = np.logaddexp(accT, -w1a[i])
    return tstar, accT - logF


@njit(cache=False)
def _seen_find(tab, keyw, key, mult):
    """Open-addressing probe; returns the slot in tab (holding the entry
    index, or -1 if the key is absent)."""
    nw = key.shape[0]
    h = np.uint64(0)
    for w in range(nw):
        h ^= key[w] * mult[w]
    h ^= h >> np.uint64(31)
    msk = np.uint64(tab.shape[0] - 1)
    j = np.int64(h & msk)
    while True:
        v = tab[j]
        if v < 0:
            return j
        ok = True
        for w in range(nw):
            if keyw[v, w] != key[w]:
                ok = False
                break
        if ok:
            return j
        j = (j + 1) & (tab.shape[0] - 1)


@njit(cache=False)
def seen_root(tab, keyw, sw0, sw1, se0, se1, kw, w0, w1, mult):
    """Insert the root completion as entry 0 of the seen table."""
    j = _seen_find(tab, keyw, kw, mult)
    tab[j] = 0
    for w in range(kw.shape[0]):
        keyw[0, w] = kw[w]
    sw0[0] = w0
    sw1[0] = w1
    se0[0] = True
    se1[0] = True


@njit(cache=False)
def seen_merge(tab, keyw, sw0, sw1, se0, se1, nseen, ckeys, U0, U1,
               ex0, ex1, slots, mult):
    """One round's H-child merge, decision-for-decision the v2 Python merge
    (insert on miss; replace on strictly-better max or equal-max with more
    exact classes).  ckeys is (H, nw) uint64 (parent XOR one-hot).  Fills
    slots[k] = seen-entry index of child k; returns the new nseen.  Entry
    capacity is a structural bound -- overflow is a hard assert, not a
    grow."""
    n = ckeys.shape[0]
    cap = sw0.shape[0]
    for k in range(n):
        key = ckeys[k]
        j = _seen_find(tab, keyw, key, mult)
        i = tab[j]
        if i < 0:
            assert nseen < cap, 'seen-table entry capacity overflow'
            tab[j] = nseen
            for w in range(key.shape[0]):
                keyw[nseen, w] = key[w]
            sw0[nseen] = U0[k]
            sw1[nseen] = U1[k]
            se0[nseen] = ex0[k]
            se1[nseen] = ex1[k]
            slots[k] = nseen
            nseen += 1
            continue
        slots[k] = i
        a = sw0[i]
        b = sw1[i]
        old_max = a if a >= b else b
        ua = U0[k]
        ub = U1[k]
        new_max = ua if ua >= ub else ub
        if new_max < old_max - 1e-12 \
                or (ex0[k] + ex1[k] > se0[i] + se1[i]
                    and new_max < old_max + 1e-12):
            sw0[i] = ua
            sw1[i] = ub
            se0[i] = ex0[k]
            se1[i] = ex1[k]
    return nseen


@njit(cache=False)
def split_on_off(det, hid, on_idx, off_idx):
    """Fill on_idx/off_idx with the k (ascending, = flatnonzero order) whose
    hidden detector is on/off in det; returns (n_on, n_off)."""
    no = 0
    nf = 0
    for k in range(hid.shape[0]):
        if det[hid[k]]:
            on_idx[no] = k
            no += 1
        else:
            off_idx[nf] = k
            nf += 1
    return no, nf


# odd 64-bit hash multipliers, one per key word (extended oddly if a graph
# ever needs more than 4 words = 256 hidden detectors)
_SEEN_MULT4 = (0x9e3779b97f4a7c15, 0xbf58476d1ce4e5b9,
               0x94d049bb133111eb, 0xd6e8feb86659fd93)


def _seen_multipliers(nw):
    return np.array([_SEEN_MULT4[w % 4] + 2 * (w // 4) for w in range(nw)],
                    np.uint64)


_EMPTY_I8 = np.zeros(0, np.int64)
TOL = 1e-4


class RCtx:
    __slots__ = ('D', 'partner', 'paired', 'pj', 'wm', 'dBv', 'A',
                 'pid', 'n', 'w_base', 'eta3', 'etaL', '_nxtL', 'row',
                 'phiM', 'bitL', 'nmL', 'nxtC', 'haveC', 'pump_nodes',
                 'conv', '_bit_cache', 'sib',
                 'xok', 'xg0', 'xbitp', 'xmk', 'xmv')

    def __init__(self, T, BND, row, pairing, w_base, K=12, warm_pump=(),
                 track_cap=5, warm_cap=0, sibling=None):
        self.row = row
        D = np.flatnonzero(row)
        n = len(D)
        self.D = D
        self.n = n
        self.w_base = float(w_base)
        partner = np.full(n, -1, dtype=np.int64)
        if len(pairing):
            md = np.asarray(pairing, dtype=np.int64).reshape(-1, 2)
            dd = md[:, 1] != -1
            ia = np.searchsorted(D, md[dd, 0])
            ib = np.searchsorted(D, md[dd, 1])
            partner[ia] = ib
            partner[ib] = ia
        self.partner = partner
        paired = partner >= 0
        self.paired = paired
        self._bit_cache = None

        # ---------- fused table construction (U-side eta3 included) ----------
        # sibling path: D == append(sibling.D, obs) (verified, not assumed)
        # copies the shared block instead of re-gathering it -- same table
        # entries, element-for-element identical output
        if sibling is not None and n == sibling.n + 1 \
                and np.array_equal(D[:n - 1], sibling.D):
            self.sib = True
            A, base_cost, dBv, wm, eta3, pj, pid = ctx_build_sibling(
                T, BND, D, partner, sibling.A, sibling.dBv)
        else:
            self.sib = False
            A, base_cost, dBv, wm, eta3, pj, pid = ctx_build(T, BND, D,
                                                             partner)
        self.A = A
        self.dBv = dBv
        self.wm = wm
        self.eta3 = eta3
        self.pj = pj
        self.pid = pid

        # ---------- L-side: anti-pump masked walk relaxation ----------
        warm = []
        if warm_cap:
            seen_pids = set()
            for node in warm_pump:
                i = self._idx(int(node))
                if i >= 0 and paired[i] and int(pid[i]) not in seen_pids:
                    warm.append(int(pid[i]))
                    seen_pids.add(int(pid[i]))
            warm = warm[:warm_cap]
        tracked = []
        used_tracked = []
        aborted_final = False
        phi = eta = None
        for _try in range(8):
            allow = _try == 0
            phi, eta, converged, drop = self._walk(
                base_cost, tracked, K, allow_abort=allow)
            used_tracked = list(tracked)
            aborted_final = allow and not converged
            if n == 0:
                break
            if not converged:
                newp = self._pump_pairs(eta, tracked, drop)
            else:
                newp = self._nonsimple_pairs(phi, tracked)
            # a context that refuses to converge is allowed a larger mask
            # (2^8 subset states) -- exponential, but only ever paid on the
            # rare divergent records, and far cheaper than escalation
            cap = track_cap if converged else max(track_cap, 8)
            if not newp or len(tracked) >= cap:
                break
            if _try == 0 and warm:
                have = {int(pid[j]) for j in tracked + newp}
                newp = newp + [w for w in warm if w not in have]
            tracked = (tracked + newp)[:cap]
        if aborted_final and n:
            phi, eta, converged, drop = self._walk(
                base_cost, used_tracked, K)
        if n and not converged:
            # slow-mixing case: extend the sweep budget (cheap, and rare)
            # before declaring non-convergence -- escalation is expensive
            phi, eta, converged, drop = self._walk(
                base_cost, used_tracked, 4 * K)
        # escalation policy (2026-08-05): a non-converged walk's labels only
        # cover rearrangements of <= K+1 pairs and may sit ABOVE the true
        # optimum for longer ones; callers must not certify or prune from
        # them.  _scan replaces this context's L-side with the trivial
        # always-valid bound, so every relevant flip escalates to explicit
        # refinement or a decoder call.
        self.conv = bool(converged) if n else True
        self.etaL = eta
        self.phiM = phi
        P = len(used_tracked)
        self.bitL = self._bit(used_tracked)
        self.nmL = 1 << P
        # nxtL (walk-argmin pointer column) and the token-chain mask cache
        # are pure functions of the final walk state; deferred to first use.
        self._nxtL = None
        self.nxtC = None
        self.haveC = None
        if warm_cap:
            self.pump_nodes = [int(D[j]) for j in used_tracked] + \
                [int(D[partner[j]]) for j in used_tracked if partner[j] >= 0]
        else:
            self.pump_nodes = ()
        # exact_flips solver state (populated by solve_exact; inert OFF)
        self.xok = None
        self.xg0 = None
        self.xbitp = None
        self.xmk = None
        self.xmv = None

    @property
    def nxtL(self):
        v = self._nxtL
        if v is None:
            if self.n:
                v = pointer_column(self.A, self.wm, self.dBv, self.paired,
                                   self.partner, self.pj, self.phiM,
                                   self.bitL, 0, 0.0)
            else:
                v = np.zeros(0, np.int64)
            self._nxtL = v
        return v

    def _idx(self, node):
        i = int(np.searchsorted(self.D, node))
        if i < self.n and self.D[i] == node:
            return i
        return -1

    def _bit(self, tracked):
        key = tuple(tracked)
        bc = self._bit_cache
        if bc is not None and bc[0] == key:
            return bc[1]
        bit = np.full(self.n, -1, dtype=np.int64)
        pid = self.pid
        for b, j in enumerate(tracked):
            bit[pid == pid[j]] = b
        self._bit_cache = (key, bit)
        return bit

    def _walk(self, base_cost, tracked, K, allow_abort=False):
        n = self.n
        if n == 0:
            return self.dBv[:, None].copy(), -self.wm, True, np.zeros(0)
        if not tracked:
            phi, eta, conv, drop = walk0(base_cost, self.dBv, self.wm,
                                         self.pj, self.paired, K,
                                         allow_abort)
            return phi[:, None], eta, conv, drop
        bit = self._bit(tracked)
        return walk_masked(base_cost, self.dBv, self.wm, self.pj,
                           self.paired, bit, len(tracked), K)

    def _pump_pairs(self, eta, tracked, drop):
        tp = np.array([int(self.pid[j]) for j in tracked], np.int64) \
            if tracked else _EMPTY_I8
        out = find_pump_pairs(self.A, eta, self.dBv, self.paired,
                              self.partner, self.pid, self.wm, drop, tp)
        return [int(v) for v in out]

    def _nonsimple_pairs(self, phi, tracked):
        if not tracked:
            bit = np.full(self.n, -1, dtype=np.int64)
            nxt = pointer_column(self.A, self.wm, self.dBv, self.paired,
                                 self.partner, self.pj, phi, bit, 0, 1e-12)
            out = nonsimple_fast(nxt, self.pid, self.partner)
            return [int(v) for v in out]
        tp = np.array([int(self.pid[j]) for j in tracked], np.int64)
        out = nonsimple_tracked(self.A, self.wm, self.dBv, self.paired,
                                self.partner, self.pj, phi,
                                self._bit(tracked), self.pid, tp)
        return [int(v) for v in out]

    # ---------- mask-aware certified chain extraction ----------
    def _chain_cache(self):
        if self.haveC is None:
            self.nxtC = np.empty((self.nmL, self.n), np.int64)
            self.haveC = np.zeros(self.nmL, np.bool_)
        return self.nxtC, self.haveC

    def _token_chain(self, val, x, mask, used0):
        nxtC, haveC = self._chain_cache()
        return token_chain(self.A, self.wm, self.dBv, self.pid, self.partner,
                           self.bitL, self.paired, self.pj, self.phiM,
                           nxtC, haveC, val, x, mask, used0)

    def chain_refine(self, ka, dH, dHB, L_rel, n_entries=2):
        """Certified refinement for adding flip row ka -> (value, cert)."""
        best = dHB[ka]
        if best <= L_rel + 1e-9:
            return best, True
        if self.n == 0:
            return best, False
        c = dH[ka] + self.etaL
        if self.n > n_entries:
            cand = np.argpartition(c, n_entries)[:n_entries]
            cand = cand[np.argsort(c[cand])]
        else:
            cand = np.argsort(c)
        for j in cand:
            j = int(j)
            if not np.isfinite(dH[ka, j]):
                continue
            val0 = dH[ka, j] - self.wm[j]
            p = int(self.partner[j])
            if p < 0:
                v, cert = val0, True
            else:
                mask0 = (1 << int(self.bitL[j])) if self.bitL[j] >= 0 else 0
                v, cert = self._token_chain(val0, p, mask0, int(self.pid[j]))
            if v < best:
                best = v
            if cert and v <= L_rel + 1e-9:
                return best, True
        return best, best <= L_rel + 1e-9

    def certify_removal(self, node, L_rel):
        i = self._idx(int(node))
        p = int(self.partner[i])
        if p < 0:
            return -self.wm[i], True
        val0 = -self.wm[i]
        mask0 = (1 << int(self.bitL[i])) if self.bitL[i] >= 0 else 0
        v, cert = self._token_chain(val0, p, mask0, int(self.pid[i]))
        return v, cert and v <= L_rel + 1e-9

    # ---------- decode-free child pairing from certified chains ----------
    def _parent_md(self, skip=(), extra=0):
        """Parent pairing rows (minus `skip` tokens) into a fresh int64
        buffer with `extra` spare rows for the caller to append; returns
        (buf, count).  Same rows in the same order as the v2 list build."""
        buf = np.empty((self.n + extra, 2), np.int64)
        c = 0
        D = self.D
        partner = self.partner
        for i in range(self.n):
            if i in skip:
                continue
            p = int(partner[i])
            if p < 0:
                buf[c, 0] = D[i]
                buf[c, 1] = -1
                c += 1
            elif i < p and p not in skip:
                buf[c, 0] = D[i]
                buf[c, 1] = D[p]
                c += 1
        return buf, c

    def child_pairing(self, node, v_rel, Trow):
        """Optimal pairing for the child completion (defect `node` toggled),
        given certified exact relative value v_rel, as an (m, 2) int64
        array. None if not reproducible cheaply."""
        tol = 1e-7
        i = self._idx(int(node))
        if i >= 0:
            # ---- removal ----
            p = int(self.partner[i])
            if p < 0:
                if abs(-self.wm[i] - v_rel) <= tol:
                    md, c = self._parent_md(skip={i})
                    return md[:c]
                return None
            # depth-1: partner to boundary
            if abs(self.eta3[i] - v_rel) <= tol:
                md, c = self._parent_md(skip={i, p}, extra=1)
                md[c, 0] = self.D[p]
                md[c, 1] = -1
                return md[:c + 1]
            mask0 = (1 << int(self.bitL[i])) if self.bitL[i] >= 0 else 0
            nxtC, haveC = self._chain_cache()
            v, cert, rec, nrec, term = token_chain_rec(
                self.A, self.wm, self.dBv, self.pid, self.partner, self.bitL,
                self.paired, self.pj, self.phiM, nxtC, haveC,
                -float(self.wm[i]), p, mask0, int(self.pid[i]))
            if cert and abs(v - v_rel) <= tol:
                skip = {i}
                chain = [int(e) for e in rec[:nrec]]
                for j in chain:
                    skip.add(j)
                    q = int(self.partner[j])
                    if q >= 0:
                        skip.add(q)
                md, c = self._parent_md(skip, extra=nrec + 1)
                prev = int(self.D[p])
                for j in chain:
                    md[c, 0] = prev
                    md[c, 1] = self.D[j]
                    c += 1
                    q = int(self.partner[j])
                    prev = int(self.D[q]) if q >= 0 else None
                if term == 0 and prev is not None:
                    md[c, 0] = prev
                    md[c, 1] = -1
                    c += 1
                return md[:c]
            return None
        # ---- addition ----
        h = int(node)
        if self.n == 0:
            if abs(Trow[-1] - v_rel) <= tol:
                return np.array(((h, -1),), np.int64)
            return None
        dH = Trow[self.D]
        dHB = float(Trow[-1])
        if abs(dHB - v_rel) <= tol:
            md, c = self._parent_md(extra=1)
            md[c, 0] = h
            md[c, 1] = -1
            return md[:c + 1]
        c = dH + self.etaL
        ncand = min(4, self.n)
        cand = np.argpartition(c, ncand - 1)[:ncand] if self.n > ncand \
            else np.arange(self.n)
        cand = cand[np.argsort(c[cand])]
        for j in cand:
            j = int(j)
            if not np.isfinite(dH[j]):
                continue
            val0 = dH[j] - self.wm[j]
            p = int(self.partner[j])
            if p < 0:
                if abs(val0 - v_rel) <= tol:
                    md, cc = self._parent_md(skip={j}, extra=1)
                    md[cc, 0] = h
                    md[cc, 1] = self.D[j]
                    return md[:cc + 1]
                continue
            # depth-1: h-j, p->boundary
            if abs(dH[j] + self.eta3[j] - v_rel) <= tol:
                md, cc = self._parent_md(skip={j, p}, extra=2)
                md[cc, 0] = h
                md[cc, 1] = self.D[j]
                md[cc + 1, 0] = self.D[p]
                md[cc + 1, 1] = -1
                return md[:cc + 2]
            mask0 = (1 << int(self.bitL[j])) if self.bitL[j] >= 0 else 0
            nxtC, haveC = self._chain_cache()
            v, cert, rec, nrec, term = token_chain_rec(
                self.A, self.wm, self.dBv, self.pid, self.partner, self.bitL,
                self.paired, self.pj, self.phiM, nxtC, haveC,
                val0, p, mask0, int(self.pid[j]))
            if cert and abs(v - v_rel) <= tol:
                skip = {j, p}
                chain = [int(e) for e in rec[:nrec]]
                for e in chain:
                    skip.add(e)
                    q = int(self.partner[e])
                    if q >= 0:
                        skip.add(q)
                md, cc = self._parent_md(skip, extra=nrec + 2)
                md[cc, 0] = h
                md[cc, 1] = self.D[j]
                cc += 1
                prev = int(self.D[p])
                for e in chain:
                    md[cc, 0] = prev
                    md[cc, 1] = self.D[e]
                    cc += 1
                    q = int(self.partner[e])
                    prev = int(self.D[q]) if q >= 0 else None
                if term == 0 and prev is not None:
                    md[cc, 0] = prev
                    md[cc, 1] = -1
                    cc += 1
                return md[:cc]
        return None

    # ---------- opt-in exact single-flip solver (exact_flips mode) ----------
    def solve_exact(self):
        """Compute the exact entry values xg0 (keeping the DFS memo for
        pairing reconstruction).  Only valid on a converged walk (the
        phiM fixpoint prune must be admissible); refuses n >= 64 / > 57
        pairs (memo key packing) and state-budget overflow -- callers
        keep the existing bounds/escalation path on False."""
        if self.xok is not None:
            return self.xok
        ok = False
        n = self.n
        if self.conv and 0 < n < 64:
            partner = self.partner
            fw = np.flatnonzero(partner > np.arange(n))
            if len(fw) <= 57:
                bitp = np.full(n, -1, np.int64)
                bitp[fw] = np.arange(len(fw))
                bitp[partner[fw]] = bitp[fw]
                g0 = np.empty(n)
                cnt = np.zeros(1, np.int64)
                for bits in (12, 16, 20):
                    mk = np.zeros(1 << bits, np.uint64)
                    mv = np.empty(1 << bits)
                    cnt[0] = 0
                    st = exact_g0_kernel(self.A, self.wm, self.dBv,
                                         partner, bitp, self.bitL,
                                         self.phiM, mk, mv, cnt,
                                         (1 << bits) // 2, g0)
                    if st == 0:
                        self.xg0 = g0
                        self.xbitp = bitp
                        self.xmk = mk
                        self.xmv = mv
                        ok = True
                        break
        self.xok = ok
        return ok

    def exact_child_pairing(self, node, v_rel, Trow):
        """child_pairing from the exact solver's argmin chain (exact_flips
        mode): same (m, 2) int64 contract.  None when the solver state is
        absent or the chain does not reproduce v_rel -- callers then fall
        back to child_pairing / a fallback decode, unchanged."""
        if not self.xok:
            return None
        tol = 1e-7
        i = self._idx(int(node))
        ent = np.empty(self.n + 1, np.int64)
        if i >= 0:
            # ---- removal ----
            if abs(self.xg0[i] - v_rel) > tol:
                return None
            p = int(self.partner[i])
            if p < 0:
                md, c = self._parent_md(skip={i})
                return md[:c]
            nent, term, ok = exact_chain_extract(
                self.A, self.wm, self.dBv, self.partner, self.xbitp,
                self.xmk, self.xmv, p,
                np.int64(1) << np.int64(self.xbitp[i]), ent)
            if not ok:
                return None
            skip = {i}
            chain = [int(ent[e]) for e in range(nent)]
            for j in chain:
                skip.add(j)
                q = int(self.partner[j])
                if q >= 0:
                    skip.add(q)
            md, c = self._parent_md(skip, extra=nent + 1)
            prev = int(self.D[p])
            for j in chain:
                md[c, 0] = prev
                md[c, 1] = self.D[j]
                c += 1
                q = int(self.partner[j])
                prev = int(self.D[q]) if q >= 0 else None
            if term == 0 and prev is not None:
                md[c, 0] = prev
                md[c, 1] = -1
                c += 1
            return md[:c]
        # ---- addition ----
        h = int(node)
        dH = Trow[self.D]
        dHB = float(Trow[-1])
        u = dH + self.xg0
        jm = int(np.argmin(u))
        um = float(u[jm])
        if dHB <= um:
            if abs(dHB - v_rel) > tol:
                return None
            md, c = self._parent_md(extra=1)
            md[c, 0] = h
            md[c, 1] = -1
            return md[:c + 1]
        if abs(um - v_rel) > tol or not np.isfinite(dH[jm]):
            return None
        j = jm
        p = int(self.partner[j])
        if p < 0:
            md, c = self._parent_md(skip={j}, extra=1)
            md[c, 0] = h
            md[c, 1] = self.D[j]
            return md[:c + 1]
        nent, term, ok = exact_chain_extract(
            self.A, self.wm, self.dBv, self.partner, self.xbitp,
            self.xmk, self.xmv, p,
            np.int64(1) << np.int64(self.xbitp[j]), ent)
        if not ok:
            return None
        skip = {j, p}
        chain = [int(ent[e]) for e in range(nent)]
        for e in chain:
            skip.add(e)
            q = int(self.partner[e])
            if q >= 0:
                skip.add(q)
        md, c = self._parent_md(skip, extra=nent + 2)
        md[c, 0] = h
        md[c, 1] = self.D[j]
        c += 1
        prev = int(self.D[p])
        for e in chain:
            md[c, 0] = prev
            md[c, 1] = self.D[e]
            c += 1
            q = int(self.partner[e])
            prev = int(self.D[q]) if q >= 0 else None
        if term == 0 and prev is not None:
            md[c, 0] = prev
            md[c, 1] = -1
            c += 1
        return md[:c]

    def flip_bounds(self, T, BND, nodes):
        if self.n == 0:
            dHB = T[nodes, BND]
            return dHB.copy(), dHB.copy(), None, dHB
        dH = T[np.ix_(nodes, self.D)]
        dHB = T[nodes, BND]
        L = np.minimum(dHB, (dH + self.etaL[None, :]).min(axis=1))
        U = np.minimum(dHB, (dH + self.eta3[None, :]).min(axis=1))
        return L, U, dH, dHB

    def removal_bounds(self, node):
        i = self._idx(int(node))
        L = self.etaL[i]
        U = self.eta3[i]
        if U - L > TOL:
            p = int(self.partner[i])
            if p >= 0:
                j = int(self.nxtL[p])
                if j >= 0:
                    g = -self.wm[i] + self.A[p, j] + \
                        greedy_value(self.A, self.wm, self.dBv, self.pid,
                                     self.partner, self.nxtL, 0.0, j,
                                     int(self.pid[i]))
                    U = min(U, -self.wm[i] + self.dBv[p], g)
                else:
                    U = min(U, -self.wm[i] + self.dBv[p])
        return L, U

    def removal_bounds_batch(self, nodes):
        """removal_bounds over all on-tokens at once (nodes must all be in
        D): one vectorized searchsorted + etaL/eta3 gathers; the greedy
        U-refinement runs per token only where U - L > TOL, with per-element
        operations identical to removal_bounds.  Returns (idx, L, U)."""
        idx = np.searchsorted(self.D, nodes)
        L = self.etaL[idx]
        U = self.eta3[idx].copy()
        for t in np.flatnonzero(U - L > TOL):
            i = int(idx[t])
            p = int(self.partner[i])
            if p >= 0:
                j = int(self.nxtL[p])
                if j >= 0:
                    g = -self.wm[i] + self.A[p, j] + \
                        greedy_value(self.A, self.wm, self.dBv, self.pid,
                                     self.partner, self.nxtL, 0.0, j,
                                     int(self.pid[i]))
                    U[t] = min(U[t], -self.wm[i] + self.dBv[p], g)
                else:
                    U[t] = min(U[t], -self.wm[i] + self.dBv[p])
        return idx, L, U


class SeenView:
    """Read-only view of the per-shot completion table.

    Keys are the v2 Python ints (bit k of the hidden pattern =
    det[hid[k]]); v3 stores them as (nseen, nw) uint64 word rows (snapshot
    copies, safe to hold across shots) and materializes the key -> slot
    dict lazily on first access.  Values are (w0, w1, exact0, exact1)
    tuples as before (insertion order preserved)."""
    __slots__ = ('_keyw', '_w0', '_w1', '_e0', '_e1', '_lazymap')

    def __init__(self, keyw, w0, w1, e0, e1):
        self._keyw = keyw
        self._w0 = w0
        self._w1 = w1
        self._e0 = e0
        self._e1 = e1
        self._lazymap = None

    @property
    def _map(self):
        m = self._lazymap
        if m is None:
            blob = self._keyw.tobytes()
            nb = self._keyw.shape[1] * 8
            m = self._lazymap = {
                int.from_bytes(blob[i * nb:(i + 1) * nb], 'little'): i
                for i in range(self._keyw.shape[0])}
        return m

    def __len__(self):
        return self._keyw.shape[0]

    def __iter__(self):
        return iter(self._map)

    def __contains__(self, key):
        return key in self._map

    def __getitem__(self, key):
        i = self._map[key]
        return (float(self._w0[i]), float(self._w1[i]),
                bool(self._e0[i]), bool(self._e1[i]))

    def get(self, key, default=None):
        i = self._map.get(key)
        if i is None:
            return default
        return (float(self._w0[i]), float(self._w1[i]),
                bool(self._e0[i]), bool(self._e1[i]))

    def keys(self):
        return self._map.keys()

    def values(self):
        for i in self._map.values():
            yield (float(self._w0[i]), float(self._w1[i]),
                   bool(self._e0[i]), bool(self._e1[i]))

    def items(self):
        for k, i in self._map.items():
            yield k, (float(self._w0[i]), float(self._w1[i]),
                      bool(self._e0[i]), bool(self._e1[i]))


class IncrementalGap:
    def __init__(self, eng, T, margin=5.0, K=12, max_depth=5,
                 max_rounds=14, tol_steps=6, slack_t=2.5, slack_g=2.5,
                 track_cap=5, warm_cap=0, exact_flips=False):
        self.eng = eng
        self.T = T
        # opt-in exact single-flip mode (see header); False is
        # byte-identical to the flag-less engine
        self.exact_flips = bool(exact_flips)
        # v1's numpy gathers inherited T.dtype; the v2 kernels hard-code
        # float64 buffers, so refuse anything else rather than silently
        # diverging from v1 on a float32 table.
        assert T.dtype == np.float64, T.dtype
        self.BND = eng.N
        self.hid = eng.hidden.astype(int)
        self.THid = np.ascontiguousarray(T[self.hid])
        self.margin = margin
        self.slack_t = slack_t
        self.slack_g = slack_g
        self.K = K
        self.track_cap = track_cap
        self.warm_cap = warm_cap
        self.max_depth = max_depth
        self.max_rounds = max_rounds
        self.tol_steps = tol_steps
        self.check_hints = False
        self.stats = dict(decodes=0, fallbacks=0, scans=0, greedy=0,
                          nonconv=0, exact=0)
        self._pow2 = [1 << k for k in range(len(self.hid))]
        self._srow = None      # scratch row for resolve() fallback decodes
        # class-1 contexts are the class-0 context plus the appended obs
        # node only when obs_det is the last graph node (true for every
        # supported engine); otherwise the sibling fast paths stay off
        self._obs_last = int(eng.obs_det) == self.BND - 1
        self.THB = np.ascontiguousarray(self.THid[:, self.BND])
        self._scr_key = None   # (H, det_len, max_rounds) of built scratch

    def _ensure_scratch(self, H, det_len):
        key = (H, det_len, self.max_rounds)
        if self._scr_key == key:
            return
        self._scr_key = key
        if len(self._pow2) != H:
            self._pow2 = [1 << k for k in range(H)]
        rounds_cap = self.max_rounds + 4
        # seen table: entry capacity is the structural bound (root + H
        # children per round); slot table >= 2x entries, power of two
        ecap = rounds_cap * H + 1
        tabsize = 8192
        while tabsize < 2 * ecap:
            tabsize *= 2
        nw = (H + 63) // 64
        self._nw = nw
        self._smult = _seen_multipliers(nw)
        self._stab = np.empty(tabsize, np.int64)
        self._skeyw = np.empty((ecap, nw), np.uint64)
        self._ssw0 = np.empty(ecap)
        self._ssw1 = np.empty(ecap)
        self._sse0 = np.empty(ecap, np.bool_)
        self._sse1 = np.empty(ecap, np.bool_)
        self._slots = np.empty(H, np.int64)
        onehot = np.zeros((H, nw), np.uint64)
        for k in range(H):
            onehot[k, k >> 6] = np.uint64(1) << np.uint64(k & 63)
        self._onehot_w = onehot
        self._ckeys = np.empty((H, nw), np.uint64)
        self._kw0 = np.empty(nw, np.uint64)
        self._pkw = np.empty(nw, np.uint64)
        # _scan / run per-round scratch
        self._L = np.empty((H, 2))
        self._U = np.empty((H, 2))
        self._du = np.empty((H, 2))
        self._exact = np.empty((H, 2), np.bool_)
        self._tU = np.empty(H)
        self._tL = np.empty(H)
        self._pos_in_add = np.empty(H, np.int64)
        self._arangeH = np.arange(H)
        self._on_idx = np.empty(H, np.int64)
        self._off_idx = np.empty(H, np.int64)
        self._hidon = np.empty(H, np.int64)
        self._dHBbuf = np.empty(H)
        self._dHbuf = [np.empty((H, 64)), np.empty((H, 64))]
        # child det-row pool (<= 11 pushes per round, structural)
        self._detpool = np.empty((rounds_cap * 11, det_len), np.bool_)

    def _dH_view(self, m, Ho, n):
        buf = self._dHbuf[m]
        if buf.shape[1] < n:
            width = buf.shape[1]
            while width < n:
                width *= 2
            buf = self._dHbuf[m] = np.empty((buf.shape[0], width))
        return buf[:Ho, :n]

    def _decode(self, row):
        self.stats['decodes'] += 1
        md = self.eng.gap_matcher.decode_to_matched_dets_array(row)
        w = float(pair_weight(md, self.T, self.BND)) if len(md) else 0.0
        return md, w

    def _ctx(self, det, m, pairing=None, w=None):
        row = det.copy()
        row[self.eng.obs_det] = bool(m)
        if pairing is None:
            pairing, w = self._decode(row)
        return RCtx(self.T, self.BND, row, pairing, w, K=self.K,
                    track_cap=self.track_cap, warm_cap=self.warm_cap)

    def _scan(self, det, ctx0, ctx1, seen, best_t_ref):
        self.stats['scans'] += 1
        self.stats['nonconv'] += (not ctx0.conv) + (not ctx1.conv)
        hid = self.hid
        H = len(hid)
        self._ensure_scratch(H, det.shape[0])
        # per-round scratch (valid until the next _scan; run() consumes the
        # returned views within the same round)
        L = self._L; U = self._U
        L.fill(0.0); U.fill(0.0)
        dHs = [None, None]; dHBs = [None, None]
        n_on, n_off = split_on_off(det, hid, self._on_idx, self._off_idx)
        on_idx = self._on_idx[:n_on]
        off_idx = self._off_idx[:n_off]
        dHB = self._dHBbuf[:n_off]
        np.take(self.THB, off_idx, out=dHB)
        srow = self._srow
        if srow is None or srow.shape != det.shape:
            srow = self._srow = np.empty_like(det)
        # class-1 tables share the class-0 gathers when ctx1 is the sibling
        # context (ctx1.D == ctx0.D + [obs]); only the obs column is new
        for m, ctx in ((0, ctx0), (1, ctx1)):
            dH = self._dH_view(m, n_off, ctx.n)
            if m == 1 and ctx.sib:
                if ctx0.n:
                    dH[:, :ctx0.n] = dHs[0]
                scan_bounds_pre(self.THid, off_idx, ctx.D[ctx.n - 1], dHB,
                                ctx.etaL, ctx.eta3, ctx.w_base, ctx.conv,
                                m, L, U, dH)
            else:
                scan_bounds(self.THid, off_idx, ctx.D, dHB, ctx.etaL,
                            ctx.eta3, ctx.w_base, ctx.conv, m, L, U, dH)
            dHs[m] = dH; dHBs[m] = dHB
            if ctx.n == 0:
                # empty class record: an added token can only boundary-match,
                # so dHB is the exact value (no on-tokens possible here)
                continue
            # exact_flips: overwrite both bounds with the solver's exact
            # values (L = U), so refine/resolve never fire for this class;
            # contexts the solver refuses keep the escalation path
            xk = self.exact_flips and ctx.solve_exact()
            if xk:
                self.stats['exact'] += 1
                exact_add_values(off_idx, dHB, dH, ctx.xg0, ctx.w_base, m,
                                 L, U)
            if n_on:
                hv = self._hidon[:n_on]
                np.take(hid, on_idx, out=hv)
                if xk:
                    idx = np.searchsorted(ctx.D, hv)
                    vr = ctx.w_base + ctx.xg0[idx]
                    L[on_idx, m] = vr
                    U[on_idx, m] = vr
                else:
                    idx, lr, ur = ctx.removal_bounds_batch(hv)
                    if not ctx.conv:
                        # same trivial bound for removals:
                        # w(D \ {h}) >= w(D) - T(h,b)
                        lr = -ctx.dBv[idx]
                    L[on_idx, m] = ctx.w_base + lr
                    U[on_idx, m] = ctx.w_base + ur
        add_idx = off_idx
        pos_in_add = self._pos_in_add
        pos_in_add.fill(-1)
        pos_in_add[add_idx] = self._arangeH[:n_off]
        exact = self._exact
        np.subtract(U, L, out=self._du)
        np.less_equal(self._du, TOL, out=exact)
        pairings = {}

        def refine(k):
            for m, ctx in ((0, ctx0), (1, ctx1)):
                if exact[k, m]:
                    continue
                self.stats['greedy'] += 1
                if pos_in_add[k] >= 0:
                    v, cert = ctx.chain_refine(pos_in_add[k], dHs[m], dHBs[m],
                                               L[k, m] - ctx.w_base)
                else:
                    v, cert = ctx.certify_removal(hid[k],
                                                  L[k, m] - ctx.w_base)
                u2 = ctx.w_base + v
                if u2 < U[k, m]:
                    U[k, m] = u2
                if U[k, m] - L[k, m] <= TOL:
                    exact[k, m] = True

        def resolve(k, classes=None):
            for m, ctx in ((0, ctx0), (1, ctx1)):
                if exact[k, m]:
                    continue
                if classes is not None and m not in classes:
                    continue
                if classes is None:
                    other = 1 - m
                    if exact[k, other] and L[k, other] >= U[k, m]:
                        continue
                row = srow
                np.copyto(row, det)
                row[hid[k]] ^= True
                row[self.eng.obs_det] = bool(m)
                md, w = self._decode(row)
                self.stats['fallbacks'] += 1
                U[k, m] = L[k, m] = w
                exact[k, m] = True
                # the decode's w is definitionally the pair-weight sum of
                # md; hints built from this entry reuse it uncomputed
                pairings[(k, m)] = (md, w)

        # ---- tier A: pin t* (certified) ----
        t_cand, g_cand = best_t_ref
        tU = np.maximum(U[:, 0], U[:, 1], out=self._tU)
        tL = np.maximum(L[:, 0], L[:, 1], out=self._tL)
        t_cand = min(t_cand, float(tU.min()))
        pool = np.flatnonzero(tL < t_cand + self.slack_t)
        for k in pool[np.argsort(tU[pool])]:
            if tL[k] >= t_cand + self.slack_t:
                continue
            if not (exact[k, 0] and exact[k, 1]):
                refine(k)
                tL[k] = max(L[k, 0], L[k, 1])
                if tL[k] >= t_cand + self.slack_t:
                    continue
                resolve(k)
            tk = max(U[k, 0], U[k, 1])
            if tk < t_cand:
                t_cand = tk
        # ---- tier A': pin the global weight floor ----
        for m in (0, 1):
            g_cand = min(g_cand, float(U[:, m].min()))
            pool = np.flatnonzero(L[:, m] < g_cand + self.slack_g)
            for k in pool[np.argsort(U[pool, m])]:
                if L[k, m] >= g_cand + self.slack_g:
                    continue
                if not exact[k, m]:
                    refine(k)
                    if L[k, m] >= g_cand + self.slack_g:
                        continue
                    resolve(k, classes=(m,))
                if U[k, m] < g_cand:
                    g_cand = float(U[k, m])
        # ---- tier B: R-quality upper bounds, no fallback ----
        tL = np.maximum(L[:, 0], L[:, 1], out=self._tL)
        for k in np.flatnonzero(((tL < t_cand + self.margin)
                                 | (L.min(axis=1) < g_cand + self.margin))
                                & ~(exact[:, 0] & exact[:, 1])):
            refine(k)
        return L, U, exact, pairings, t_cand, g_cand

    def run(self, det0, w0, root_md=None):
        """Search from the ML-completed record det0 with both-class root
        weights w0.  root_md, when given, is the pair (class-0, class-1) of
        matched-dets arrays of the root completion exactly as
        decode_to_matched_dets_array returns them on the two rows run()
        would otherwise decode in its first round; those two decodes are
        then skipped, so stats['decodes'] drops by exactly 2 per shot --
        the ONLY permitted stats delta, and only when root_md is passed
        (the default None is byte-identical to v2)."""
        hid = self.hid
        H = len(hid)
        self._ensure_scratch(H, det0.shape[0])
        pow2 = self._pow2
        nw = self._nw
        kb = np.packbits(det0[hid], bitorder='little').tobytes()
        key0 = int.from_bytes(kb, 'little')
        # seen table: numba open-addressing map keyed by the bit pattern as
        # nw uint64 words; values in SoA slot arrays (insertion-ordered,
        # matching the v2 dict-of-lists value-for-value)
        tab = self._stab
        tab.fill(-1)
        keyw = self._skeyw
        ssw0 = self._ssw0; ssw1 = self._ssw1
        sse0 = self._sse0; sse1 = self._sse1
        kw0 = self._kw0
        kw0[:] = np.frombuffer(kb + b'\x00' * (8 * nw - len(kb)), np.uint64)
        seen_root(tab, keyw, ssw0, ssw1, sse0, sse1, kw0,
                  float(w0[0]), float(w0[1]), self._smult)
        nseen = 1
        slots = self._slots
        ckeys = self._ckeys
        pkw = self._pkw
        onehot = self._onehot_w
        t_root = float(np.sort(w0)[1])
        best_t = t_root
        best_g = float(np.min(w0))

        # dets: key -> (det row, seen-table slot of the key)
        dets = {key0: (det0, 0)}
        pump_nodes = set()
        # pair_hint values: ('r', md, w) from a resolve() fallback decode
        # (w reused -- definitionally the pair-weight sum of md);
        # ('c', ctx, (k, v_rel)) lazy child pairing, computed at pop;
        # ('m', md, None) caller-provided root pairing (root_md)
        pair_hint = {}
        if root_md is not None:
            pair_hint[(key0, 0)] = ('m', root_md[0], None)
            pair_hint[(key0, 1)] = ('m', root_md[1], None)
        cnt = 0
        queue = [(t_root, cnt, key0, 0, t_root)]
        scanned = set()
        rounds = 0
        stale = 0
        detpool = self._detpool
        while queue and rounds < self.max_rounds + 4:
            _, _, key, depth, t_parent = heapq.heappop(queue)
            if key in scanned:
                continue
            scanned.add(key)
            rounds += 1
            det, ridx = dets[key]
            cpair = []
            for m in (0, 1):
                hint = pair_hint.get((key, m))
                row = det.copy(); row[self.eng.obs_det] = bool(m)
                if hint is None:
                    md, w = self._decode(row)
                else:
                    tag, ha, hb = hint
                    if tag == 'c':
                        md = ha.child_pairing(int(hid[hb[0]]), hb[1],
                                              self.THid[hb[0]])
                        w = None
                    elif tag == 'e':
                        # exact_flips child: argmin-chain reconstruction
                        # first, then the unchanged walk-based fallback
                        md = ha.exact_child_pairing(int(hid[hb[0]]), hb[1],
                                                    self.THid[hb[0]])
                        if md is None:
                            md = ha.child_pairing(int(hid[hb[0]]), hb[1],
                                                  self.THid[hb[0]])
                        w = None
                    else:
                        md = ha; w = hb
                    if md is None:
                        md, w = self._decode(row)
                    else:
                        if w is None:
                            w = float(pair_weight(md, self.T, self.BND)) \
                                if len(md) else 0.0
                        # root_md ('m') is the decode of this exact row by
                        # caller contract, and its md-sum w is bitwise the
                        # w_base the skipped decode would have produced; the
                        # seen-slot value it would be checked against is w0
                        # from decode_batch, a DIFFERENT estimator (differs
                        # by up to ~2e-6 nats), so the 1e-6 staleness check
                        # does not apply to it
                        if tag != 'm' and (sse1[ridx] if m else sse0[ridx]) \
                                and abs(w - (ssw1[ridx] if m
                                             else ssw0[ridx])) > 1e-6:
                            md, w = self._decode(row)  # hint mismatch: refuse
                        elif self.check_hints:
                            ids = md[md >= 0] if len(md) else np.zeros(0, int)
                            defs = np.flatnonzero(row)
                            assert len(ids) == len(defs) and \
                                np.array_equal(np.sort(ids), defs), \
                                'infeasible hint pairing'
                ctx = RCtx(self.T, self.BND, row, md, w, K=self.K,
                           warm_pump=pump_nodes, track_cap=self.track_cap,
                           warm_cap=self.warm_cap,
                           sibling=cpair[0] if m and self._obs_last
                           else None)
                pump_nodes.update(ctx.pump_nodes)
                cpair.append(ctx)
            ctx0, ctx1 = cpair
            L, U, exact, pairings, t_cand, g_cand = self._scan(
                det, ctx0, ctx1, None, (best_t, best_g))
            best_t = min(best_t, t_cand)
            best_g = min(best_g, g_cand)
            pkw[:] = np.frombuffer(key.to_bytes(8 * nw, 'little'),
                                   np.uint64)
            np.bitwise_xor(onehot, pkw, out=ckeys)
            nseen = seen_merge(tab, keyw, ssw0, ssw1, sse0, sse1, nseen,
                               ckeys, U[:, 0], U[:, 1], exact[:, 0],
                               exact[:, 1], slots, self._smult)
            tU = np.maximum(U[:, 0], U[:, 1], out=self._tU)
            kbest = int(np.argmin(tU))
            if tU[kbest] < best_t - 1e-12:
                best_t = float(tU[kbest])
                stale = 0
            else:
                stale += 1
            tL = np.maximum(L[:, 0], L[:, 1], out=self._tL)
            children = []
            if depth + 1 < self.max_depth:
                cand = np.flatnonzero(tL <= t_parent + 1e-12)
                cand = cand[np.argsort(tU[cand])][:10]
                children.extend(int(k) for k in cand)
            if kbest not in children and stale <= self.tol_steps:
                children.append(kbest)
            for k in children:
                k2 = key ^ pow2[k]
                if k2 in scanned or k2 in dets:
                    continue
                det2 = detpool[cnt]
                np.copyto(det2, det)
                det2[hid[k]] ^= True
                for m, ctx in ((0, ctx0), (1, ctx1)):
                    e = pairings.get((k, m))
                    if e is not None:
                        pair_hint[(k2, m)] = ('r', e[0], e[1])
                    elif exact[k, m]:
                        # deferred child pairing: the ctx is immutable after
                        # this round and its chain cache value-idempotent,
                        # so computing at pop time yields the pairing v2
                        # computed here ('e': solver-certified value; pop
                        # reconstructs from the DFS memo first)
                        tg = 'e' if ctx.xok else 'c'
                        pair_hint[(k2, m)] = (
                            tg, ctx, (k, float(U[k, m]) - ctx.w_base))
                dets[k2] = (det2, int(slots[k]))
                cnt += 1
                heapq.heappush(queue,
                               (float(tU[k]), cnt, k2, depth + 1,
                                float(tU[k])))
        tstar, R = epilogue_kernel(ssw0[:nseen], ssw1[:nseen])
        return float(tstar), float(R), SeenView(
            keyw[:nseen].copy(), ssw0[:nseen].copy(), ssw1[:nseen].copy(),
            sse0[:nseen].copy(), sse1[:nseen].copy())
