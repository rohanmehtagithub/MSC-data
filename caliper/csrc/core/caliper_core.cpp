// caliper._core -- the Caliper search (stage B) and score (stage C) in C++.
//
// A bitwise port of the production numba search kernel (v4_body and the
// v4_* kernels of the frozen fusion.py; the interpreted reference path is
// shipped in caliper/_reference/fusion.py).  Every float expression, its
// evaluation order, every tie-break and every table probe order is the
// numba kernel's.  Four pieces are exact replicas of library internals
// rather than "equivalent" code:
//   * npy_argsort  : numpy npysort aquicksort_double (SMALL_QUICKSORT 15,
//                    median-of-3, introsort depth 2*msb(n), heapsort
//                    fallback, insertion sort below 16) -- what np.argsort
//                    does on float64 in the interpreted path.
//   * nb_argsort   : numba's own quicksort (numba/misc/quicksort.py,
//                    SMALL_QUICKSORT 15, median-of-3, lt = lt_floats), used
//                    by np.argsort *inside* an njit region, which is what
//                    find_pump_pairs calls.
//   * pairwise_sum : numpy's pairwise summation tree (blocksize 128,
//                    8-way unroll) -- the replica of _pairwise_sum.
//   * npy_logaddexp: numpy npy_math_internal.h logaddexp, which is also
//                    what numba lowers np.logaddexp to (same log1p/exp
//                    libm calls).
// caliper/_api.py checks the two sort replicas against the numpy and numba
// actually installed before it uses this module.
//
// Compiled with strict IEEE semantics (-ffp-contract=off, no fast-math):
// the numba kernels that carry fastmath=FM only ever do elementwise adds
// and min-reductions, both of which are bit-stable under reassociation, so
// strict scalar evaluation reproduces them.
//
// Bail contract: Engine::body() returns a V4_BAIL_* code and emits nothing
// whenever it meets a state it cannot handle exactly (more than 63 defects in
// a context, a walk that does not converge, a solver refusal, an arena
// capacity, ...).  The caller then scores the shot on the interpreted path.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define CP_HAVE_NEON 1
#endif
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

namespace caliper_core {
namespace {

// ---- arena constants (the production numba kernel's _V4_* values) ---------
constexpr int MAXN = 64;         // _V4_MAXN
constexpr int MAXNM = 64;        // _V4_MAXNM
constexpr int MAXS = 72;         // _V4_MAXS
constexpr int SCRW = 2 * MAXN + 8;   // 136

constexpr double INFV = std::numeric_limits<double>::infinity();
constexpr uint64_t XMULT = 0x9E3779B97F4A7C15ull;
// numpy NPY_LOGE2
constexpr double NPY_LOGE2 = 0.693147180559945286227;

// bail codes (V4_*)
enum {
  V4_OK = 0,
  V4_BAIL_N = 2,
  V4_BAIL_MASK = 3,
  V4_BAIL_NONCONV = 4,
  V4_BAIL_SOLVER = 5,
  V4_BAIL_NOTEXACT = 6,
  V4_BAIL_HINT = 7,
  V4_BAIL_STALE = 8,
  V4_BAIL_NODES = 9,
  V4_BAIL_SORT = 10,
  V4_BAIL_SEEN = 11,
  V4_BAIL_OBS = 12,
  V4_BAIL_MEMO = 13,
  V4_BAIL_PAIRS = 14,
  V4_BAIL_CTX = 15
};

// cxF / cxI / cx_si planes
enum { _X_WM = 0, _X_DBV = 1, _X_ETA3 = 2, _X_ETAL = 3, _X_G0 = 4, _NCXF = 5 };
enum { _X_D = 0, _X_PARTNER = 1, _X_PJ = 2, _X_PID = 3, _X_BITL = 4,
       _X_BITP = 5, _NCXI = 6 };
enum { _S_N = 0, _S_NM = 1, _S_CONV = 2, _S_XOK = 3, _S_MCNT = 4,
       _S_TIER = 5, _NCXSI = 6 };
// scrF planes
enum { _R_ETA = 0, _R_DROP = 1, _R_PHIN = 2, _R_DNEW = 3, _R_ETAROW = 4,
       _R_VAL = 5, _R_NEGDROP = 6, _R_VALS = 7, _R_PHI = 8, _R_FBEST = 9,
       _NSCRF = 10 };
// scrI planes
enum { _R_TRACKED = 0, _R_USED = 1, _R_NEWP = 2, _R_NXT = 3, _R_PC = 4,
       _R_ORDER = 5, _R_CUR = 6, _R_PD = 7, _R_REV = 8, _R_TP = 9,
       _R_SEEN = 10, _R_ENT = 11, _R_DTMP = 12, _R_FX = 13, _R_FS = 14,
       _R_FMTR = 15, _R_FNC = 16, _R_FC = 17, _R_FSEL = 18, _R_JB = 19,
       _NSCRI = 20 };
// scrB planes
enum { _R_ALIVE = 0, _R_HAVE = 1, _R_SKIP = 2, _NSCRB = 3 };
// scr2F / scr2I row blocks
enum { _R2_BASECOST = 0, _R2_FPPCOST = 1, _R2_PHIW = 2, _R2_CLST = 3 };
enum { _R2_CJST = 0, _R2_NSCACHE = 1, _R2_HIST = 2 };
// hidxI / hidxF planes
enum { _H_ON = 0, _H_OFF = 1, _H_CAND = 2, _H_SORT = 3, _H_CHILD = 4,
       _H_STKL = 5, _H_STKR = 6, _H_STKD = 7, _NHIDXI = 8 };
enum { _H_TU = 0, _H_TL = 1, _H_CV = 2, _NHIDXF = 3 };
// node metadata columns / hint tags
enum { _N_ND = 0, _N_RIDX = 1, _N_SCAN = 2 };
enum { _T_NONE = 0, _T_R = 1, _T_C = 2, _T_E = 3, _T_M = 4 };


// -------------------------------------------------------------------------
// numpy / numba library replicas
// -------------------------------------------------------------------------

// numpy npysort DOUBLE_LT (== numba lt_floats)
static inline bool npy_lt(double a, double b) {
  return a < b || (b != b && a == a);
}

// numpy npy_aheapsort_double on tosort[lo:lo+n]
static void aheapsort(const double* v, int64_t* tosort, int64_t lo,
                      int64_t n) {
  int64_t lv = n >> 1;
  while (lv > 0) {
    int64_t tmp = tosort[lo + lv - 1];
    int64_t i = lv;
    int64_t j = lv << 1;
    while (j <= n) {
      if (j < n && npy_lt(v[tosort[lo + j - 1]], v[tosort[lo + j]])) j += 1;
      if (npy_lt(v[tmp], v[tosort[lo + j - 1]])) {
        tosort[lo + i - 1] = tosort[lo + j - 1];
        i = j;
        j += j;
      } else {
        break;
      }
    }
    tosort[lo + i - 1] = tmp;
    lv -= 1;
  }
  int64_t nn = n;
  while (nn > 1) {
    int64_t tmp = tosort[lo + nn - 1];
    tosort[lo + nn - 1] = tosort[lo];
    nn -= 1;
    int64_t i = 1;
    int64_t j = 2;
    while (j <= nn) {
      if (j < nn && npy_lt(v[tosort[lo + j - 1]], v[tosort[lo + j]])) j += 1;
      if (npy_lt(v[tmp], v[tosort[lo + j - 1]])) {
        tosort[lo + i - 1] = tosort[lo + j - 1];
        i = j;
        j += j;
      } else {
        break;
      }
    }
    tosort[lo + i - 1] = tmp;
  }
}

// replica of v4_argsort_npy (numpy aquicksort_double); tosort preloaded 0..num-1
static void npy_argsort(const double* v, int64_t* tosort, int64_t num,
                        int64_t* stk_l, int64_t* stk_r, int64_t* stk_d) {
  if (num < 2) return;
  int64_t pl = 0, pr = num - 1, sp = 0, cdepth = 0;
  int64_t u = num;
  while (u >> 1) { u >>= 1; cdepth += 1; }
  cdepth *= 2;
  for (;;) {
    if (cdepth < 0) {
      aheapsort(v, tosort, pl, pr - pl + 1);
    } else {
      while ((pr - pl) > 15) {
        int64_t pm = pl + ((pr - pl) >> 1);
        int64_t t;
        if (npy_lt(v[tosort[pm]], v[tosort[pl]])) {
          t = tosort[pm]; tosort[pm] = tosort[pl]; tosort[pl] = t;
        }
        if (npy_lt(v[tosort[pr]], v[tosort[pm]])) {
          t = tosort[pr]; tosort[pr] = tosort[pm]; tosort[pm] = t;
        }
        if (npy_lt(v[tosort[pm]], v[tosort[pl]])) {
          t = tosort[pm]; tosort[pm] = tosort[pl]; tosort[pl] = t;
        }
        double vp = v[tosort[pm]];
        int64_t pi = pl;
        int64_t pj = pr - 1;
        t = tosort[pm]; tosort[pm] = tosort[pj]; tosort[pj] = t;
        for (;;) {
          pi += 1;
          while (npy_lt(v[tosort[pi]], vp)) pi += 1;
          pj -= 1;
          while (npy_lt(vp, v[tosort[pj]])) pj -= 1;
          if (pi >= pj) break;
          t = tosort[pi]; tosort[pi] = tosort[pj]; tosort[pj] = t;
        }
        int64_t pk = pr - 1;
        t = tosort[pi]; tosort[pi] = tosort[pk]; tosort[pk] = t;
        if (pi - pl < pr - pi) {
          stk_l[sp] = pi + 1; stk_r[sp] = pr; pr = pi - 1;
        } else {
          stk_l[sp] = pl; stk_r[sp] = pi - 1; pl = pi + 1;
        }
        cdepth -= 1;
        stk_d[sp] = cdepth;
        sp += 1;
      }
      for (int64_t pi = pl + 1; pi <= pr; ++pi) {
        int64_t vi = tosort[pi];
        double vpp = v[vi];
        int64_t pj = pi;
        int64_t pk = pi - 1;
        while (pj > pl && npy_lt(vpp, v[tosort[pk]])) {
          tosort[pj] = tosort[pk];
          pj -= 1;
          pk -= 1;
        }
        tosort[pj] = vi;
      }
    }
    if (sp == 0) break;
    sp -= 1;
    pr = stk_r[sp];
    pl = stk_l[sp];
    cdepth = stk_d[sp];
  }
}

// numba's own np.argsort (numba/misc/quicksort.py run_quicksort1, is_argsort,
// lt = lt_floats).  R must be preloaded with 0..n-1.
static void nb_insertion_sort(const double* A, int64_t* R, int64_t low,
                              int64_t high) {
  if (high <= low) return;
  for (int64_t i = low + 1; i <= high; ++i) {
    int64_t k = R[i];
    double v = A[k];
    int64_t j = i;
    while (j > low && npy_lt(v, A[R[j - 1]])) {
      R[j] = R[j - 1];
      j -= 1;
    }
    R[j] = k;
  }
}

static int64_t nb_partition(const double* A, int64_t* R, int64_t low,
                            int64_t high) {
  int64_t mid = (low + high) >> 1;
  int64_t t;
  if (npy_lt(A[R[mid]], A[R[low]])) { t = R[low]; R[low] = R[mid]; R[mid] = t; }
  if (npy_lt(A[R[high]], A[R[mid]])) { t = R[high]; R[high] = R[mid]; R[mid] = t; }
  if (npy_lt(A[R[mid]], A[R[low]])) { t = R[low]; R[low] = R[mid]; R[mid] = t; }
  double pivot = A[R[mid]];
  t = R[high]; R[high] = R[mid]; R[mid] = t;
  int64_t i = low;
  int64_t j = high - 1;
  for (;;) {
    while (i < high && npy_lt(A[R[i]], pivot)) i += 1;
    while (j >= low && npy_lt(pivot, A[R[j]])) j -= 1;
    if (i >= j) break;
    t = R[i]; R[i] = R[j]; R[j] = t;
    i += 1;
    j -= 1;
  }
  t = R[i]; R[i] = R[high]; R[high] = t;
  return i;
}

static void nb_argsort(const double* A, int64_t* R, int64_t n) {
  for (int64_t i = 0; i < n; ++i) R[i] = i;
  if (n < 2) return;
  int64_t stack_lo[100], stack_hi[100];
  stack_lo[0] = 0;
  stack_hi[0] = n - 1;
  int64_t ns = 1;
  while (ns > 0) {
    ns -= 1;
    int64_t low = stack_lo[ns];
    int64_t high = stack_hi[ns];
    while (high - low >= 15) {
      int64_t i = nb_partition(A, R, low, high);
      if (high - i > i - low) {
        if (high > i) { stack_lo[ns] = i + 1; stack_hi[ns] = high; ns += 1; }
        high = i - 1;
      } else {
        if (i > low) { stack_lo[ns] = low; stack_hi[ns] = i - 1; ns += 1; }
        low = i + 1;
      }
    }
    nb_insertion_sort(A, R, low, high);
  }
}

// numpy pairwise summation replica (== _pairwise_sum)
static double pairwise_sum(const double* a, int64_t lo, int64_t n) {
  if (n < 8) {
    double s = 0.0;
    for (int64_t i = 0; i < n; ++i) s += a[lo + i];
    return s;
  }
  if (n <= 128) {
    double r0 = a[lo], r1 = a[lo + 1], r2 = a[lo + 2], r3 = a[lo + 3];
    double r4 = a[lo + 4], r5 = a[lo + 5], r6 = a[lo + 6], r7 = a[lo + 7];
    int64_t i = 8;
    while (i < n - (n % 8)) {
      r0 += a[lo + i];
      r1 += a[lo + i + 1];
      r2 += a[lo + i + 2];
      r3 += a[lo + i + 3];
      r4 += a[lo + i + 4];
      r5 += a[lo + i + 5];
      r6 += a[lo + i + 6];
      r7 += a[lo + i + 7];
      i += 8;
    }
    double res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
    while (i < n) { res += a[lo + i]; i += 1; }
    return res;
  }
  int64_t n2 = n / 2;
  n2 -= n2 % 8;
  return pairwise_sum(a, lo, n2) + pairwise_sum(a, lo + n2, n - n2);
}

// numpy npy_logaddexp (== what numba lowers np.logaddexp to)
static inline double npy_logaddexp(double x, double y) {
  if (x == y) return x + NPY_LOGE2;
  double tmp = x - y;
  if (tmp > 0) return x + std::log1p(std::exp(-tmp));
  if (tmp <= 0) return y + std::log1p(std::exp(tmp));
  return tmp;
}

// v4_logaddexp: exact short circuit + npy_logaddexp
static inline double v4_logaddexp(double x, double y) {
  double tmp = x - y;
  if (tmp >= 38.0 && (x >= 1.0 || x <= -1.0)) return x;
  if (tmp <= -38.0 && (y >= 1.0 || y <= -1.0)) return y;
  return npy_logaddexp(x, y);
}

// -------------------------------------------------------------------------
// Epilogues.  w is the seen table's weight pairs interleaved as
// w[2i] = w0[i], w[2i+1] = w1[i]; n = nseen (>= 1 structurally: seen_root
// always inserts the root completion as entry 0).
//
// EPI_CHAIN (default) is the production kernel: two order-pinned
// logaddexp chains, bitwise v4_epilogue.
//
// EPI_LIBM / EPI_SIMD ('fast' mode) evaluate the same two sums unordered:
//   t*  = min_i max(w0, w1)          -- a PURE min-reduction, so it stays
//   mT  = min_i min(w0, w1)             bit-exact for any input
//   sT  = SUM_i [exp(mT - w0) + exp(mT - w1)]   unordered, 4 lanes
//   sF  = SUM_i  exp(t* - max(w0, w1))          unordered, 4 lanes
//   R   = (t* - mT) + (log sT - log sF)
// which is exactly logT - logF with each chain shifted by its own minimum.
// The summation ORDER changes (that is the whole point: the lanes are
// independent), so R moves by a few times 1e-13 nats -- below the pinned
// chain's own error against fsum -- and no released dB bin moves.
// Measured maxima: 5.436e-13 over the 10,000-shot test fixture, and
// 1.014e-12 over 10,000,000 shots of the same circuit, the worst case on
// record -- t* stayed bitwise on every shot and no 1 dB or 1/3 dB bin of R
// moved.  The tests gate at 2e-12 accordingly.
// EPI_SIMD adds a NEON float64x2 exp (EPI_LIBM on other targets); its
// argument range here is [-inf, 0].
enum { EPI_CHAIN = 0, EPI_LIBM = 1, EPI_SIMD = 2 };

// degree-11 Taylor exp with Cody-Waite range reduction (the scalar tail of
// EPI_SIMD); kept as validated, so the |dR| bound above applies
static const double FE_C2 = 1.0 / 2.0;
static const double FE_C3 = 1.0 / 6.0;
static const double FE_C4 = 1.0 / 24.0;
static const double FE_C5 = 1.0 / 120.0;
static const double FE_C6 = 1.0 / 720.0;
static const double FE_C7 = 1.0 / 5040.0;
static const double FE_C8 = 1.0 / 40320.0;
static const double FE_C9 = 1.0 / 362880.0;
static const double FE_C10 = 1.0 / 3628800.0;
static const double FE_C11 = 1.0 / 39916800.0;
static const double FE_LOG2E = 1.442695040888963407360;
static const double FE_LN2HI = 6.93147180369123816490e-01;
static const double FE_LN2LO = 1.90821492927058770002e-10;

static inline double fastexp(double x) {
  const double t = x * FE_LOG2E;
  const double nr = std::nearbyint(t);
  const double r = (x - nr * FE_LN2HI) - nr * FE_LN2LO;
  double p = FE_C11;
  p = p * r + FE_C10; p = p * r + FE_C9;  p = p * r + FE_C8;
  p = p * r + FE_C7;  p = p * r + FE_C6;  p = p * r + FE_C5;
  p = p * r + FE_C4;  p = p * r + FE_C3;  p = p * r + FE_C2;
  p = p * r + 1.0;    p = p * r + 1.0;
  int64_t ni = (int64_t)nr;
  if (ni < -1000) return 0.0;
  uint64_t bits = (uint64_t)(int64_t)(ni + 1023) << 52;
  double sc;
  std::memcpy(&sc, &bits, 8);
  return p * sc;
}

#ifdef CP_HAVE_NEON
static inline float64x2_t vfastexp(float64x2_t x) {
  const float64x2_t t = vmulq_n_f64(x, FE_LOG2E);
  const float64x2_t nr = vrndnq_f64(t);
  float64x2_t r = vfmsq_f64(x, nr, vdupq_n_f64(FE_LN2HI));
  r = vfmsq_f64(r, nr, vdupq_n_f64(FE_LN2LO));
  // Estrin instead of Horner on the same degree-11 Taylor coefficients:
  // 13 FMAs at depth 5 rather than 11 at depth 11.  The epilogue is
  // latency-bound on these chains (four in flight per 4-entry block), so
  // the shorter tree is what matters.  Same polynomial, different
  // bracketing, so R moves by ~1 ulp of the poly -- inside the |dR|
  // bound above.
  const float64x2_t r2 = vmulq_f64(r, r);
  const float64x2_t r4 = vmulq_f64(r2, r2);
  const float64x2_t a0 = vaddq_f64(vdupq_n_f64(1.0), r);
  const float64x2_t a1 = vfmaq_f64(vdupq_n_f64(FE_C2), vdupq_n_f64(FE_C3), r);
  const float64x2_t a2 = vfmaq_f64(vdupq_n_f64(FE_C4), vdupq_n_f64(FE_C5), r);
  const float64x2_t a3 = vfmaq_f64(vdupq_n_f64(FE_C6), vdupq_n_f64(FE_C7), r);
  const float64x2_t a4 = vfmaq_f64(vdupq_n_f64(FE_C8), vdupq_n_f64(FE_C9), r);
  const float64x2_t a5 = vfmaq_f64(vdupq_n_f64(FE_C10), vdupq_n_f64(FE_C11), r);
  const float64x2_t b0 = vfmaq_f64(a0, r2, a1);
  const float64x2_t b1 = vfmaq_f64(a2, r2, a3);
  const float64x2_t b2 = vfmaq_f64(a4, r2, a5);
  const float64x2_t c0 = vfmaq_f64(b1, r4, b2);
  const float64x2_t p = vfmaq_f64(b0, r4, c0);
  const int64x2_t ni = vcvtq_s64_f64(vmaxq_f64(nr, vdupq_n_f64(-1000.0)));
  int64x2_t bits = vshlq_n_s64(vaddq_s64(ni, vdupq_n_s64(1023)), 52);
  return vmulq_f64(p, vreinterpretq_f64_s64(bits));
}
#endif

// v4_epilogue: two INDEPENDENT order-pinned logaddexp chains stepped in
// one interleaved loop, so each chain keeps its own serial order (bitwise)
// while the machine overlaps the two exp/log1p dependency chains.
static void epi_chain(const double* w, int64_t n, double* tstar_out,
                      double* R_out) {
  double a0 = w[0], b0 = w[1];
  double h0 = a0 >= b0 ? a0 : b0;
  double tstar = h0;
  double acc = -h0;
  double accT = -a0;
  accT = v4_logaddexp(accT, -b0);
  for (int64_t i = 1; i < n; ++i) {
    double a = w[i * 2 + 0];
    double b = w[i * 2 + 1];
    double h = a >= b ? a : b;
    if (h < tstar) tstar = h;        // min over the same set, same NaN rule
    acc = v4_logaddexp(acc, -h);
    accT = v4_logaddexp(accT, -a);
    accT = v4_logaddexp(accT, -b);
  }
  *tstar_out = tstar;
  *R_out = accT - acc;
}

// t* / mT min pass.  Written with compare-select (never fmin/fmax): FMIN
// and FMAX implement IEEE minNum/maxNum, which disagree with the scalar
// `a >= b ? a : b` when an operand is NaN, and t* has to stay bit-exact
// for every input, not just the finite ones.
static inline void epi_minpass(const double* w, int64_t n, double* tstar_out,
                               double* mT_out) {
  double tstar = INFV, mT = INFV;
  int64_t i = 0;
#ifdef CP_HAVE_NEON
  float64x2_t vt = vdupq_n_f64(INFV), vm = vdupq_n_f64(INFV);
  for (; i + 2 <= n; i += 2) {
    float64x2x2_t p = vld2q_f64(w + i * 2);   // {w0[i],w0[i+1]}, {w1..}
    uint64x2_t ge = vcgeq_f64(p.val[0], p.val[1]);
    float64x2_t h = vbslq_f64(ge, p.val[0], p.val[1]);
    float64x2_t lo = vbslq_f64(ge, p.val[1], p.val[0]);
    vt = vbslq_f64(vcltq_f64(h, vt), h, vt);
    vm = vbslq_f64(vcltq_f64(lo, vm), lo, vm);
  }
  // horizontal combine: NaN never replaces in either form, and min over a
  // set of non-NaN doubles is order independent
  double t0 = vgetq_lane_f64(vt, 0), t1 = vgetq_lane_f64(vt, 1);
  double m0 = vgetq_lane_f64(vm, 0), m1 = vgetq_lane_f64(vm, 1);
  tstar = t1 < t0 ? t1 : t0;
  mT = m1 < m0 ? m1 : m0;
#endif
  for (; i < n; ++i) {
    const double a = w[i * 2 + 0], b = w[i * 2 + 1];
    const double h = a >= b ? a : b, lo = a >= b ? b : a;
    if (h < tstar) tstar = h;
    if (lo < mT) mT = lo;
  }
  *tstar_out = tstar;
  *mT_out = mT;
}

// EPI_LIBM: four independent scalar accumulator lanes per sum, libm exp,
// with the T-sum folded onto the F-sum:
//     sT = sum_i [exp(mT - a_i) + exp(mT - b_i)]
//        = sum_i [exp(mT - h_i) + exp(mT - lo_i)]
//        = exp(mT - tstar) * sum_i exp(tstar - h_i) + sum_i exp(mT - lo_i)
//        = exp(mT - tstar) * sF + sL,
// because h_i = max(a_i, b_i), lo_i = min(a_i, b_i) and sF is already
// being accumulated.  That is two exps per seen entry instead of three
// (mT <= tstar <= h_i, so every argument is still <= 0 and the scale
// factor is <= 1).
static void epi_libm(const double* w, int64_t n, double* tstar_out,
                     double* R_out) {
  double tstar, mT;
  epi_minpass(w, n, &tstar, &mT);
  double l0 = 0.0, l1 = 0.0, l2 = 0.0, l3 = 0.0;
  double f0 = 0.0, f1 = 0.0, f2 = 0.0, f3 = 0.0;
  int64_t i = 0;
  for (; i + 4 <= n; i += 4) {
    const double a0 = w[i * 2 + 0], b0 = w[i * 2 + 1];
    const double a1 = w[i * 2 + 2], b1 = w[i * 2 + 3];
    const double a2 = w[i * 2 + 4], b2 = w[i * 2 + 5];
    const double a3 = w[i * 2 + 6], b3 = w[i * 2 + 7];
    const bool g0 = a0 >= b0, g1 = a1 >= b1, g2 = a2 >= b2, g3 = a3 >= b3;
    l0 += std::exp(mT - (g0 ? b0 : a0));
    l1 += std::exp(mT - (g1 ? b1 : a1));
    l2 += std::exp(mT - (g2 ? b2 : a2));
    l3 += std::exp(mT - (g3 ? b3 : a3));
    f0 += std::exp(tstar - (g0 ? a0 : b0));
    f1 += std::exp(tstar - (g1 ? a1 : b1));
    f2 += std::exp(tstar - (g2 ? a2 : b2));
    f3 += std::exp(tstar - (g3 ? a3 : b3));
  }
  for (; i < n; ++i) {
    const double a = w[i * 2 + 0], b = w[i * 2 + 1];
    const bool g = a >= b;
    l0 += std::exp(mT - (g ? b : a));
    f0 += std::exp(tstar - (g ? a : b));
  }
  const double sL = (l0 + l1) + (l2 + l3);
  const double sF = (f0 + f1) + (f2 + f3);
  const double sT = std::exp(mT - tstar) * sF + sL;
  *tstar_out = tstar;
  *R_out = (tstar - mT) + (std::log(sT) - std::log(sF));
}

// EPI_SIMD: the same two unordered sums with the NEON float64x2 exp and
// four lanes (two float64x2 accumulators per sum),
// with the same sT = exp(mT - tstar) * sF + sL fold as EPI_LIBM, i.e.
// four vfastexp per four entries instead of six.
static void epi_simd(const double* w, int64_t n, double* tstar_out,
                     double* R_out) {
#ifndef CP_HAVE_NEON
  epi_libm(w, n, tstar_out, R_out);
#else
  double tstar, mT;
  epi_minpass(w, n, &tstar, &mT);
  float64x2_t l0 = vdupq_n_f64(0.0), l1 = vdupq_n_f64(0.0);
  float64x2_t f0 = vdupq_n_f64(0.0), f1 = vdupq_n_f64(0.0);
  const float64x2_t vmT = vdupq_n_f64(mT), vts = vdupq_n_f64(tstar);
  int64_t i = 0;
  for (; i + 4 <= n; i += 4) {
    float64x2x2_t p0 = vld2q_f64(w + i * 2);
    float64x2x2_t p1 = vld2q_f64(w + i * 2 + 4);
    const float64x2_t a0 = p0.val[0], b0 = p0.val[1];
    const float64x2_t a1 = p1.val[0], b1 = p1.val[1];
    const uint64x2_t g0 = vcgeq_f64(a0, b0), g1 = vcgeq_f64(a1, b1);
    const float64x2_t h0 = vbslq_f64(g0, a0, b0);
    const float64x2_t h1 = vbslq_f64(g1, a1, b1);
    const float64x2_t k0 = vbslq_f64(g0, b0, a0);
    const float64x2_t k1 = vbslq_f64(g1, b1, a1);
    l0 = vaddq_f64(l0, vfastexp(vsubq_f64(vmT, k0)));
    l1 = vaddq_f64(l1, vfastexp(vsubq_f64(vmT, k1)));
    f0 = vaddq_f64(f0, vfastexp(vsubq_f64(vts, h0)));
    f1 = vaddq_f64(f1, vfastexp(vsubq_f64(vts, h1)));
  }
  double sL = vaddvq_f64(vaddq_f64(l0, l1));
  double sF = vaddvq_f64(vaddq_f64(f0, f1));
  for (; i < n; ++i) {
    const double a = w[i * 2 + 0], b = w[i * 2 + 1];
    const bool g = a >= b;
    sL += fastexp(mT - (g ? b : a));
    sF += fastexp(tstar - (g ? a : b));
  }
  const double sT = fastexp(mT - tstar) * sF + sL;
  *tstar_out = tstar;
  *R_out = (tstar - mT) + (std::log(sT) - std::log(sF));
#endif
}

static void epi_dispatch(const double* w, int64_t n, int mode,
                         double* tstar_out, double* R_out) {
  if (mode == EPI_SIMD) epi_simd(w, n, tstar_out, R_out);
  else if (mode == EPI_LIBM) epi_libm(w, n, tstar_out, R_out);
  else epi_chain(w, n, tstar_out, R_out);
}


static inline int64_t ss_left(const int64_t* D, int64_t n, int64_t key) {
  int64_t lo = 0, hi = n;
  while (lo < hi) {
    int64_t mid = (lo + hi) >> 1;
    if (D[mid] < key) lo = mid + 1; else hi = mid;
  }
  return lo;
}

// -------------------------------------------------------------------------
// Engine
// -------------------------------------------------------------------------
class Engine {
 public:
  // ---- graph-fixed ----
  int64_t Tn = 0;                  // BND + 1
  std::vector<double> T_;
  std::vector<double> THid_;
  // node-major transpose THidT_[node * H + i] == THid_[i * Tn + node]: the
  // class-value min runs j-outer / i-inner over it, which keeps each i's
  // min chain in the same j order (bitwise) while turning 168 scattered
  // row touches per j into one contiguous 168-double sweep.
  std::vector<double> THidT_;
  std::vector<double> THB_;
  std::vector<int64_t> hid_;
  std::vector<int32_t> khid_;
  int64_t K, max_depth, max_rounds, tol_steps, track_cap, BND, obs, H, nw;
  int64_t MAXCTX, MAXNODES, MEMOCAP, ECAP, NSMALL, MTINY;
  int64_t tabsize, ntab, HW;
  double TOLv;

  // ---- arena ----
  std::vector<double> cxF, cx_A, cx_phiM, cx_sf, cx_mlogv;
  std::vector<int64_t> cxI, cx_si;
  std::vector<uint8_t> cxB;
  std::vector<uint64_t> cx_mlogk;
  std::vector<double> scrF, scr2F;
  std::vector<int64_t> scrI, scr2I;
  std::vector<uint8_t> scrB;
  std::vector<int64_t> mdbuf;
  // Only the U plane is materialised.  In this configuration every writer
  // of L/U (class_values, class_values_empty and the on-token loop) stores
  // the SAME value into both, so L[i, m] == U[i, m] bit for bit; hence
  //   ex[k, m] = (U - L <= TOL)  ==  isfinite(U[k, m])
  //              (finite -> 0 <= TOL true; +-inf / NaN -> NaN <= TOL false)
  //   tL[k]    = max(L[k, 0], L[k, 1])  ==  tU[k].
  // plane-major: Uc_[m * H + k].  class_values then writes 168
  // consecutive doubles per class (vectorises, no strided store), and the
  // consumers (exactness test, tU, column minima, seen_merge) read the two
  // planes as two sequential streams.
  std::vector<double> Uc_;
  std::vector<uint8_t> exm;
  std::vector<int64_t> hidxI;
  std::vector<double> hidxF;
  std::vector<uint64_t> ndtab;
  uint64_t tgen_ = 0;
  // Per seen entry, the (scan round, toggled hidden index) it was created
  // from, packed as (r << 16) | k, with entry 0 (the root) tagged -1.
  // The key words themselves are never stored: they are
  // nd_keyw[scan_node_[r]] ^ onehot[k], which seen_table() rebuilds on
  // demand.  4 bytes per entry instead of nw * 8 = 24.
  std::vector<int32_t> sref_;
  // seen-table weights/exact flags interleaved as [2*i + m]: seen_merge
  // and both epilogue chains touch both columns of an entry together, so
  // one cache line per entry instead of four arrays.
  std::vector<double> swp_;
  std::vector<uint8_t> sep_;
  // seen-index map per scan round + the scan order, for the hash-free
  // duplicate test in seen_merge
  std::vector<int32_t> rslots_;
  std::vector<int64_t> scan_node_;
  std::vector<int32_t> colbuf_;
  std::vector<uint64_t> kwbuf, onehot, smult;
  std::vector<uint64_t> nd_keyw;
  std::vector<int64_t> nd_D, nd_meta, nd_hi, hp_i;
  std::vector<double> nd_hf, hp_f;
  // One 32-byte slot per memo entry instead of three parallel arrays:
  // a probe used to touch mg[], mk[] and mv[] at the same random index in
  // three regions 36 KB apart, i.e. three cache lines; now it is one.
  // 32 rather than 24 bytes so a slot never straddles a line.
  struct MSlot { uint64_t key; double val; int64_t gen; int64_t pad; };
  std::vector<MSlot> mem_all;
  // per-walker emitted-label masks for nonsimple_fast
  std::vector<uint64_t> nsf_seen_;
  int64_t state[4] = {0, 0, 0, 0};
  int64_t o1_[MAXN], o2_[MAXN];    // numba-argsort scratch (find_pump_pairs)

  // per-shot inputs staged into the arena
  std::vector<uint8_t> det0_;
  double w0_[2];
  std::vector<int64_t> rmd0_, rmd1_;
  int64_t nrmd0_ = 0, nrmd1_ = 0;


  // outputs / counters
  double out_tstar = 0.0, out_R = 0.0;
  int64_t out_rounds = 0, out_nseen = 0, out_nexact = 0, out_bailround = 0;
  // epilogue selection: epi_mode_ is the engine default, epi_run_ the
  // mode the current shot actually ran (a per-call override wins)
  int epi_mode_ = EPI_CHAIN;
  int epi_run_ = EPI_CHAIN;


  Engine(py::array_t<double, py::array::c_style | py::array::forcecast> T,
         py::array_t<double, py::array::c_style | py::array::forcecast> THid,
         py::array_t<double, py::array::c_style | py::array::forcecast> THB,
         py::array_t<int64_t, py::array::c_style | py::array::forcecast> hid,
         py::array_t<int64_t, py::array::c_style | py::array::forcecast> cfg,
         py::array_t<double, py::array::c_style | py::array::forcecast> cfgf,
         int epi_mode) {
    if (epi_mode < EPI_CHAIN || epi_mode > EPI_SIMD)
      throw std::runtime_error("epi_mode must be 0 (chain), 1 (libm) or 2");
    epi_mode_ = epi_mode;
    epi_run_ = epi_mode;
    auto c = cfg.unchecked<1>();
    if (cfg.shape(0) < 16) throw std::runtime_error("cfg too short");
    K = c(0); max_depth = c(1); max_rounds = c(2); tol_steps = c(3);
    track_cap = c(4); BND = c(5); obs = c(6); H = c(7); nw = c(8);
    if (c(9) != MAXN) throw std::runtime_error("MAXN mismatch");
    if (c(10) != MAXNM) throw std::runtime_error("MAXNM mismatch");
    MAXCTX = c(11); MAXNODES = c(12); MEMOCAP = c(13); ECAP = c(14);
    NSMALL = c(15);
    TOLv = cfgf.at(3);

    Tn = T.shape(1);
    if (T.shape(0) != Tn) throw std::runtime_error("T not square");
    if (BND + 1 != Tn) throw std::runtime_error("BND/T shape mismatch");
    T_.assign(T.data(), T.data() + Tn * Tn);
    if (THid.shape(0) != H || THid.shape(1) != Tn)
      throw std::runtime_error("THid shape");
    THid_.assign(THid.data(), THid.data() + H * Tn);
    THidT_.assign((size_t)Tn * H, 0.0);
    for (int64_t i = 0; i < H; ++i)
      for (int64_t d = 0; d < Tn; ++d)
        THidT_[(size_t)d * H + i] = THid_[(size_t)i * Tn + d];

    THB_.assign(THB.data(), THB.data() + H);
    hid_.assign(hid.data(), hid.data() + H);
    // inverse of hid_: khid_[d] is the hidden index carried by detector d,
    // or -1.  The root used to probe det0 at all H hidden positions; with
    // the inverse it reads only the (few) detectors that actually fired.
    khid_.assign(Tn, -1);
    for (int64_t k = 0; k < H; ++k) {
      if (hid_[k] < 0 || hid_[k] >= Tn)
        throw std::runtime_error("hid out of range");
      khid_[hid_[k]] = k;
    }

    int64_t rounds_cap = max_rounds + 4;
    if (MAXCTX != 2 * rounds_cap) throw std::runtime_error("MAXCTX");
    if (MAXNODES != rounds_cap * 11 + 2) throw std::runtime_error("MAXNODES");
    if (ECAP != rounds_cap * H + 1) throw std::runtime_error("ECAP");
    tabsize = 8192;
    while (tabsize < 2 * ECAP) tabsize *= 2;
    ntab = 512;
    while (ntab < 2 * MAXNODES) ntab *= 2;
    MTINY = 512;  // _V4_MTINY
    HW = H > 160 ? H : 160;

    cxF.assign(MAXCTX * _NCXF * MAXN, 0.0);
    cxI.assign(MAXCTX * _NCXI * MAXN, 0);
    cxB.assign(MAXCTX * MAXN, 0);
    cx_A.assign((size_t)MAXCTX * MAXN * MAXN, 0.0);
    cx_phiM.assign((size_t)MAXCTX * MAXN * MAXNM, 0.0);
    cx_si.assign(MAXCTX * _NCXSI, 0);
    cx_sf.assign(MAXCTX, 0.0);
    cx_mlogk.assign((size_t)MAXCTX * MEMOCAP, 0);
    cx_mlogv.assign((size_t)MAXCTX * MEMOCAP, 0.0);
    scrF.assign(_NSCRF * SCRW, 0.0);
    scrI.assign(_NSCRI * SCRW, 0);
    scrB.assign(_NSCRB * SCRW, 0);
    scr2F.assign(4 * MAXS * MAXS, 0.0);
    scr2I.assign(3 * MAXS * MAXS, 0);
    mdbuf.assign(SCRW * 2, 0);
    Uc_.assign(H * 2, 0.0);
    exm.assign(H * 2, 1);
    hidxI.assign(_NHIDXI * HW, 0);
    hidxF.assign(_NHIDXF * HW, 0.0);
    if (ECAP >= 65535 || MAXNODES >= 65535)
      throw std::runtime_error("slot-table index field too small");
    if (nw < 1 || nw > 8)
      throw std::runtime_error("nw out of range (key stack buffers are 8)");
    ndtab.assign(ntab, 0);
    sref_.assign(ECAP, -1);
    swp_.assign(2 * ECAP, 0.0);
    sep_.assign(2 * ECAP, 0);
    rslots_.assign((size_t)rounds_cap * H, 0);
    scan_node_.assign(rounds_cap, 0);
    colbuf_.assign(H, -1);
    kwbuf.assign(3 * nw, 0);
    onehot.assign(H * nw, 0);
    for (int64_t k = 0; k < H; ++k)
      onehot[k * nw + (k >> 6)] = (uint64_t)1 << (uint64_t)(k & 63);
    static const uint64_t MULT4[4] = {0x9e3779b97f4a7c15ull,
                                      0xbf58476d1ce4e5b9ull,
                                      0x94d049bb133111ebull,
                                      0xd6e8feb86659fd93ull};
    smult.assign(nw, 0);
    for (int64_t w = 0; w < nw; ++w)
      smult[w] = MULT4[w % 4] + 2 * (uint64_t)(w / 4);
    nd_keyw.assign(MAXNODES * nw, 0);
    nd_D.assign(MAXNODES * MAXN, 0);
    nd_meta.assign(MAXNODES * 3, 0);
    nd_hi.assign(MAXNODES * 2 * 3, 0);
    nd_hf.assign(MAXNODES * 2, 0.0);
    hp_f.assign(MAXNODES * 2, 0.0);
    hp_i.assign(MAXNODES * 4, 0);
    mem_all.assign(MTINY + NSMALL, MSlot{0, 0.0, 0, 0});
    nsf_seen_.assign(MAXN, 0);
    det0_.assign(BND, 0);
    rmd0_.assign(SCRW * 2, 0);
    rmd1_.assign(SCRW * 2, 0);
  }

  // ---- small accessors ----
  inline double* ctxF(int64_t cs, int p) { return &cxF[(cs * _NCXF + p) * MAXN]; }
  inline int64_t* ctxI(int64_t cs, int p) { return &cxI[(cs * _NCXI + p) * MAXN]; }
  inline uint8_t* ctxB(int64_t cs) { return &cxB[cs * MAXN]; }
  inline double* ctxA(int64_t cs) { return &cx_A[(size_t)cs * MAXN * MAXN]; }
  inline double* ctxPhiM(int64_t cs) { return &cx_phiM[(size_t)cs * MAXN * MAXNM]; }
  inline double* sF(int p) { return &scrF[p * SCRW]; }
  inline int64_t* sI(int p) { return &scrI[p * SCRW]; }
  inline uint8_t* sB(int p) { return &scrB[p * SCRW]; }
  inline double* s2F(int b) { return &scr2F[(size_t)b * MAXS * MAXS]; }
  inline int64_t* s2I(int b) { return &scr2I[(size_t)b * MAXS * MAXS]; }
  inline int64_t* hI(int p) { return &hidxI[p * HW]; }
  inline double* hF(int p) { return &hidxF[p * HW]; }

  // ---- seen / node table probe ------------------------------------
  // _seen_find with two bit-neutral changes:
  //   * the "empty" test is a per-shot generation stamp instead of a -1
  //     sentinel, so the 64 KB slot table is never refilled;
  //   * each occupied slot carries a 16-bit fingerprint of its own hash, so
  //     the multi-word key compare (a second random memory touch) only runs
  //     when the fingerprints match.
  // Both leave the probe sequence and its outcome identical: a slot is
  // occupied in exactly the same cases and a key matches in exactly the
  // same cases.  Layout: [gen:32 | fp:16 | idx+1:16].
  struct Probe { int64_t slot; int64_t idx; uint64_t fp; };

  inline Probe table_find(const uint64_t* tab, uint64_t tmask,
                          const uint64_t* keyw, const uint64_t* key) const {
    uint64_t h = 0;
    for (int64_t w = 0; w < nw; ++w) h ^= key[w] * smult[w];
    h ^= h >> 31;
    return table_probe(tab, tmask, keyw, key, h);
  }

  inline Probe table_probe(const uint64_t* tab, uint64_t tmask,
                           const uint64_t* keyw, const uint64_t* key,
                           uint64_t h) const {
    const uint64_t fp = (h >> 32) & 0xFFFFu;
    const uint64_t gen = tgen_;
    int64_t j = (int64_t)(h & tmask);
    for (;;) {
      uint64_t v = tab[j];
      if ((v >> 32) != gen) return Probe{j, -1, fp};
      if (((v >> 16) & 0xFFFFu) == fp) {
        int64_t vi = (int64_t)(v & 0xFFFFu) - 1;
        bool ok = true;
        for (int64_t w = 0; w < nw; ++w) {
          if (keyw[vi * nw + w] != key[w]) { ok = false; break; }
        }
        if (ok) return Probe{j, vi, fp};
      }
      j = (j + 1) & (int64_t)tmask;
    }
  }

  inline uint64_t slot_word(uint64_t fp, int64_t idx) const {
    return (tgen_ << 32) | (fp << 16) | (uint64_t)(idx + 1);
  }

  // One round's H-child merge, with no hash table at all.
  //
  // The seen set is exactly
  //     {root_key} U { key(q) ^ e_j : q a node already scanned, 0<=j<H }
  // because those are the only keys anything ever inserts.  So a child
  // key  p ^ e_k  of the node p scanned this round duplicates an existing
  // entry in only two ways:
  //   * p ^ e_k == root_key, i.e. popcount(p ^ root_key) == 1 and k is
  //     that bit -- the child falls back onto seen entry 0;
  //   * p ^ e_k == q ^ e_j for an earlier scanned q, i.e.
  //     p ^ q == e_k ^ e_j, i.e. popcount(p ^ q) == 2 with the set bits
  //     at {a, b}; then child a of p is child b of q and child b of p is
  //     child a of q (the only two solutions).
  // popcount(p ^ q) == 1 cannot collide (one bit can never equal
  // e_k ^ e_j, which always has two), and two children of the same node
  // never collide with each other, so the whole duplicate set is known
  // up front from at most `nscan` three-word XOR/popcounts -- at most 17
  // of them, against H = 168 random hash probes per round.
  //
  // rslots_[r * H + k] is the seen index child k got in scan round r,
  // which is what turns a hit (q = round r, child j) into an index.  The
  // resulting table is identical: same entries, same insertion order,
  // same indices, same merge decisions -- the insert loop below is the
  // old one with `col[k]` in place of the probe result.
  int64_t seen_merge(int64_t nseen, int64_t r_cur, const uint64_t* pkey,
                     const double* U0, const double* U1, const uint8_t* ex) {
    int32_t* __restrict col = colbuf_.data();
    for (int64_t k = 0; k < H; ++k) col[k] = -1;
    // root_key == nd_keyw[0] (node 0 is the root, and seen entry 0 is its
    // key); the +e_k child of a 1-bit neighbour of the root is entry 0.
    {
      uint64_t d0 = 0;
      int64_t pc = 0, pos = -1;
      for (int64_t w = 0; w < nw; ++w) {
        d0 = pkey[w] ^ nd_keyw[w];
        if (d0) {
          pc += __builtin_popcountll(d0);
          if (pc > 1) break;
          pos = w * 64 + __builtin_ctzll(d0);
        }
      }
      if (pc == 1) col[pos] = 0;
    }
    for (int64_t r = 0; r < r_cur; ++r) {
      const uint64_t* qk = &nd_keyw[scan_node_[r] * nw];
      int64_t pc = 0, a = -1, b = -1;
      for (int64_t w = 0; w < nw; ++w) {
        uint64_t x = pkey[w] ^ qk[w];
        if (!x) continue;
        pc += __builtin_popcountll(x);
        if (pc > 2) break;
        int64_t t = w * 64 + __builtin_ctzll(x);
        if (a < 0) a = t; else b = t;
        x &= x - 1;
        if (x) b = w * 64 + __builtin_ctzll(x);
      }
      if (pc != 2) continue;
      const int32_t* rs = &rslots_[r * H];
      col[a] = rs[b];
      col[b] = rs[a];
    }
    int32_t* __restrict rs = &rslots_[r_cur * H];
    const int32_t refbase = (int32_t)(r_cur << 16);
    for (int64_t k = 0; k < H; ++k) {
      const int64_t i = col[k];
      const double ua = U0[k];
      const double ub = U1[k];
      const int e0 = ex[k * 2 + 0] ? 1 : 0;
      const int e1 = ex[k * 2 + 1] ? 1 : 0;
      if (i < 0) {
        sref_[nseen] = refbase | (int32_t)k;
        swp_[nseen * 2 + 0] = ua;
        swp_[nseen * 2 + 1] = ub;
        sep_[nseen * 2 + 0] = (uint8_t)e0;
        sep_[nseen * 2 + 1] = (uint8_t)e1;
        rs[k] = (int32_t)nseen;
        nseen += 1;
        continue;
      }
      rs[k] = (int32_t)i;
      double a = swp_[i * 2 + 0];
      double b = swp_[i * 2 + 1];
      double old_max = a >= b ? a : b;
      double new_max = ua >= ub ? ua : ub;
      int s0 = sep_[i * 2 + 0] ? 1 : 0;
      int s1 = sep_[i * 2 + 1] ? 1 : 0;
      if (new_max < old_max - 1e-12 ||
          (e0 + e1 > s0 + s1 && new_max < old_max + 1e-12)) {
        swp_[i * 2 + 0] = ua;
        swp_[i * 2 + 1] = ub;
        sep_[i * 2 + 0] = (uint8_t)e0;
        sep_[i * 2 + 1] = (uint8_t)e1;
      }
    }
    return nseen;
  }

  // ---- memo ----
  inline void memo_probe(const MSlot* m, int64_t nslot,
                         int64_t gen, uint64_t key, int64_t* slot_out,
                         bool* hit) const {
    uint64_t h = key * XMULT;
    h ^= h >> 29;
    int64_t slot = (int64_t)(h & (uint64_t)(nslot - 1));
    for (;;) {
      const MSlot& e = m[slot];
      if (e.gen != gen) { *slot_out = slot; *hit = false; return; }
      if (e.key == key) { *slot_out = slot; *hit = true; return; }
      slot = (slot + 1) & (nslot - 1);
    }
  }

  inline bool memo_get(const MSlot* m, int64_t nslot, int64_t gen,
                       uint64_t key, double* out) const {
    uint64_t h = key * XMULT;
    h ^= h >> 29;
    int64_t slot = (int64_t)(h & (uint64_t)(nslot - 1));
    for (;;) {
      const MSlot& e = m[slot];
      if (e.gen != gen) return false;
      if (e.key == key) { *out = e.val; return true; }
      slot = (slot + 1) & (nslot - 1);
    }
  }

  void memo_load(const uint64_t* logk, const double* logv, int64_t cnt,
                 MSlot* m, int64_t nslot, int64_t gen) {
    for (int64_t i = 0; i < cnt; ++i) {
      uint64_t key = logk[i];
      uint64_t h = key * XMULT;
      h ^= h >> 29;
      int64_t slot = (int64_t)(h & (uint64_t)(nslot - 1));
      while (m[slot].gen == gen) slot = (slot + 1) & (nslot - 1);
      m[slot].key = key;
      m[slot].val = logv[i];
      m[slot].gen = gen;
    }
  }

  // ---- ctx_build ----
  void ctx_build(const int64_t* D, int64_t n, const int64_t* partner,
                 double* A, double* base_cost, double* dBv, double* wm,
                 double* eta3, int64_t* pj, int64_t* pid) {
    for (int64_t i = 0; i < n; ++i) {
      const double* Ti = &T_[D[i] * Tn];
      double* Ai = A + i * MAXN;
      double* Bi = base_cost + i * MAXS;
      for (int64_t j = 0; j < n; ++j) {
        double v = Ti[D[j]];
        Ai[j] = v;
        Bi[j] = v;
      }
      dBv[i] = Ti[BND];
    }
    for (int64_t i = 0; i < n; ++i) {
      int64_t p = partner[i];
      base_cost[i * MAXS + i] = INFV;
      if (p >= 0) {
        pj[i] = p;
        wm[i] = A[i * MAXN + p];
        pid[i] = i < p ? i : p;
        base_cost[i * MAXS + p] = INFV;
      } else {
        pj[i] = i;
        wm[i] = dBv[i];
        pid[i] = i;
      }
    }
    for (int64_t i = 0; i < n; ++i) {
      int64_t p = partner[i];
      if (p >= 0) eta3[i] = -wm[i] + dBv[p];
      else eta3[i] = -wm[i] + 0.0;
    }
  }

  // ---- walk0 ----
  // One sweep used to be five loops over x/j: eta, the O(n^2) phin
  // relaxation, the phin-vs-phi equality scan, the dnew/max/copy-back,
  // and the drop copy.  At the fixture's n = 5.5 those four O(n) loops
  // cost about as much as the O(n^2) one.  Now there are two: eta, and
  // one fused pass that relaxes x, tests it against the old phi, records
  // dnew, tracks the max and writes phi back in place (phin disappears
  // entirely).  Writing phi[x] inside the pass is safe because the
  // relaxation reads eta[], which was frozen from the previous phi at the
  // top of the sweep, not phi itself.  When nothing changed the writes
  // are no-ops, so breaking out after them is the same state the early
  // `break` left.  `drop` is then rotated by pointer instead of copied.
  bool walk0(const double* base_cost, const double* dBv, const double* wm,
             const int64_t* pj, const uint8_t* paired, int64_t Kk,
             bool allow_abort, int64_t n, double* phi, double* eta0,
             double* drop, double* eta, double* dnew) {
    double* dprev = drop;
    double* dnw = dnew;
    for (int64_t x = 0; x < n; ++x) { phi[x] = dBv[x]; dprev[x] = 0.0; }
    bool conv = false;
    for (int64_t sweep = 0; sweep < Kk; ++sweep) {
      for (int64_t j = 0; j < n; ++j) {
        if (paired[j]) eta[j] = phi[pj[j]] - wm[j];
        else eta[j] = -wm[j];
      }
      bool same = true;
      double mx_new = -INFV;
      for (int64_t x = 0; x < n; ++x) {
        const double* bc = base_cost + x * MAXS;
        double b0 = dBv[x], b1 = INFV, b2 = INFV, b3 = INFV;
        int64_t j = 0;
        while (j + 3 < n) {
          double v0 = bc[j] + eta[j];
          double v1 = bc[j + 1] + eta[j + 1];
          double v2 = bc[j + 2] + eta[j + 2];
          double v3 = bc[j + 3] + eta[j + 3];
          if (v0 < b0) b0 = v0;
          if (v1 < b1) b1 = v1;
          if (v2 < b2) b2 = v2;
          if (v3 < b3) b3 = v3;
          j += 4;
        }
        while (j < n) {
          double v = bc[j] + eta[j];
          if (v < b0) b0 = v;
          j += 1;
        }
        if (b1 < b0) b0 = b1;
        if (b2 < b0) b0 = b2;
        if (b3 < b0) b0 = b3;
        const double old = phi[x];
        if (b0 != old) same = false;
        const double d = old - b0;
        dnw[x] = d;
        if (d > mx_new) mx_new = d;
        phi[x] = b0;
      }
      if (same) { conv = true; break; }
      if (allow_abort && sweep >= 6 && mx_new > 0.5) {
        double mx_old = -INFV;
        for (int64_t x = 0; x < n; ++x)
          if (dprev[x] > mx_old) mx_old = dprev[x];
        if (std::fabs(mx_new - mx_old) < 1e-9) {
          double* t = dprev; dprev = dnw; dnw = t;
          break;
        }
      }
      double* t = dprev; dprev = dnw; dnw = t;
    }
    if (dprev != drop)
      for (int64_t x = 0; x < n; ++x) drop[x] = dprev[x];
    for (int64_t j = 0; j < n; ++j) {
      if (paired[j]) eta0[j] = phi[pj[j]] - wm[j];
      else eta0[j] = -wm[j];
    }
    return conv;
  }

  // ---- walk_masked ----
  bool walk_masked(const double* base_cost, const double* dBv,
                   const double* wm, const int64_t* pj, const uint8_t* paired,
                   const int64_t* bit, int64_t P, int64_t Kk, int64_t n,
                   double* phi, double* eta0, double* drop, double* phiT,
                   double* eta_row, double* phin, int64_t* pc,
                   int64_t* order) {
    int64_t nm = (int64_t)1 << P;
    bool conv = true;
    for (int64_t m = 0; m < nm; ++m) {
      int64_t cc = 0;
      for (int64_t b = 0; b < P; ++b) if ((m >> b) & 1) cc += 1;
      pc[m] = cc;
    }
    int64_t k = 0;
    for (int64_t c = P; c >= 0; --c)
      for (int64_t m = 0; m < nm; ++m)
        if (pc[m] == c) { order[k] = m; k += 1; }
    for (int64_t x = 0; x < n; ++x) drop[x] = 0.0;
    for (int64_t oi = 0; oi < nm; ++oi) {
      int64_t msk = order[oi];
      if (msk == nm - 1) {
        for (int64_t x = 0; x < n; ++x) phi[msk * MAXS + x] = dBv[x];
      } else {
        int64_t up = msk;
        for (int64_t b = 0; b < P; ++b) {
          if (((msk >> b) & 1) == 0) { up = msk | ((int64_t)1 << b); break; }
        }
        for (int64_t x = 0; x < n; ++x)
          phi[msk * MAXS + x] = phi[up * MAXS + x];
      }
      double* pm = phi + msk * MAXS;
      bool lvl_conv = false;
      for (int64_t sweep = 0; sweep < Kk; ++sweep) {
        for (int64_t j = 0; j < n; ++j) {
          int64_t bj = bit[j];
          if (bj >= 0 && ((msk >> bj) & 1) == 1) {
            eta_row[j] = INFV;
          } else if (paired[j]) {
            int64_t bv = bj >= 0 ? ((int64_t)1 << bj) : 0;
            if (bv) eta_row[j] = phi[(msk | bv) * MAXS + pj[j]] - wm[j];
            else eta_row[j] = pm[pj[j]] - wm[j];
          } else {
            eta_row[j] = -wm[j];
          }
        }
        bool changed = false;
        for (int64_t x = 0; x < n; ++x) {
          const double* bc = base_cost + x * MAXS;
          double b0 = dBv[x], b1 = INFV, b2 = INFV, b3 = INFV;
          int64_t j = 0;
          while (j + 3 < n) {
            double v0 = bc[j] + eta_row[j];
            double v1 = bc[j + 1] + eta_row[j + 1];
            double v2 = bc[j + 2] + eta_row[j + 2];
            double v3 = bc[j + 3] + eta_row[j + 3];
            if (v0 < b0) b0 = v0;
            if (v1 < b1) b1 = v1;
            if (v2 < b2) b2 = v2;
            if (v3 < b3) b3 = v3;
            j += 4;
          }
          while (j < n) {
            double v = bc[j] + eta_row[j];
            if (v < b0) b0 = v;
            j += 1;
          }
          if (b1 < b0) b0 = b1;
          if (b2 < b0) b0 = b2;
          if (b3 < b0) b0 = b3;
          phin[x] = b0;
          if (b0 != pm[x]) changed = true;
        }
        if (!changed) { lvl_conv = true; break; }
        if (msk == 0) {
          for (int64_t x = 0; x < n; ++x) drop[x] = pm[x] - phin[x];
        }
        for (int64_t x = 0; x < n; ++x) pm[x] = phin[x];
      }
      if (!lvl_conv) conv = false;
    }
    for (int64_t j = 0; j < n; ++j) {
      if (paired[j]) {
        int64_t bj = bit[j];
        int64_t fm = bj >= 0 ? ((int64_t)1 << bj) : 0;
        eta0[j] = phi[fm * MAXS + pj[j]] - wm[j];
      } else {
        eta0[j] = -wm[j];
      }
    }
    for (int64_t x = 0; x < n; ++x)
      for (int64_t msk = 0; msk < nm; ++msk)
        phiT[x * MAXNM + msk] = phi[msk * MAXS + x];
    return conv;
  }

  // ---- pointer_column ----
  void pointer_column(const double* A, const double* wm, const double* dBv,
                      const uint8_t* paired, const int64_t* partner,
                      const int64_t* pj, const double* phi,
                      const int64_t* bit, int64_t mask, double eps,
                      int64_t n, int64_t* nxt, double* eta) {
    for (int64_t j = 0; j < n; ++j) {
      int64_t bj = bit[j];
      if (bj >= 0 && ((mask >> bj) & 1) == 1) {
        eta[j] = INFV;
      } else if (paired[j]) {
        int64_t cm = mask | (bj >= 0 ? ((int64_t)1 << bj) : 0);
        eta[j] = phi[pj[j] * MAXNM + cm] - wm[j];
      } else {
        eta[j] = -wm[j];
      }
    }
    // The two exclusions (j == x, j == x's partner) were two branches on
    // every inner iteration of an O(n^2) loop.  Parking +inf in those
    // two eta slots for the duration of the row removes both: A + inf is
    // +inf (and NaN if A were -inf), and neither is ever < best, so the
    // argmin -- including its first-strict-minimum tie-break -- sees
    // exactly the same candidates.  eta is restored before the row ends.
    for (int64_t x = 0; x < n; ++x) {
      const double* __restrict Ax = A + x * MAXN;
      const int64_t px = (paired[x] && partner[x] != x) ? partner[x] : -1;
      const double sx = eta[x];
      eta[x] = INFV;
      double sp = 0.0;
      if (px >= 0) { sp = eta[px]; eta[px] = INFV; }
      double best = INFV;
      int64_t am = 0;
      for (int64_t j = 0; j < n; ++j) {
        const double v = Ax[j] + eta[j];
        if (v < best) { best = v; am = j; }
      }
      eta[x] = sx;
      if (px >= 0) eta[px] = sp;
      if (dBv[x] <= best + eps) nxt[x] = -1;
      else nxt[x] = am;
    }
  }

  // ---- nonsimple_fast ----
  // n walkers stepped in lockstep through the fixed functional map
  //     c -> partner[nxt[c]],  emitting the pair label pid[nxt[c]],
  // stopping the moment any live walker emits a label it has emitted
  // before.  Three reformulations, all exact:
  //   * the live set is a uint64 bitmask, so a step visits only live
  //     walkers (the port re-scanned all n every pass and tested a byte);
  //   * each walker's history is a uint64 mask of the pair ids it has
  //     emitted -- pid is in [0, n) and n < 64 -- so the repeat test is
  //     one shift instead of the O(t) scan of hist[s][x], and the
  //     hist plane disappears;
  //   * the answer is "the <=3 smallest distinct repeated labels", which
  //     the port built by collecting them, insertion-sorting and
  //     uniquing; ORing them into a mask and taking its lowest set bits
  //     gives the same list with no sort at all.
  // Five passes over x per step become two over the live set, and the
  // split is kept exactly where it was (kill/label, then repeat/advance)
  // so that "everything died in the kill pass" and "everything died in
  // the advance pass" still report at the same step, as in the numba
  // kernel.
  int64_t nonsimple_fast(const int64_t* nxt, const int64_t* pid,
                         const int64_t* partner, int64_t n, int64_t* out,
                         int64_t* cur, int64_t* pd, int64_t* jb,
                         uint64_t* seenm) {
    if (n == 0) return 0;
    for (int64_t x = 0; x < n; ++x) { cur[x] = x; seenm[x] = 0; }
    uint64_t alive = (n >= 64) ? ~(uint64_t)0
                               : (((uint64_t)1 << (uint64_t)n) - 1);
    for (int64_t t = 0; t < 16; ++t) {
      uint64_t a1 = 0;
      for (uint64_t a = alive; a;) {
        const uint64_t xb = a & (~a + 1);
        const int64_t x = (int64_t)__builtin_ctzll(a);
        a ^= xb;
        const int64_t j = nxt[cur[x]];
        if (j < 0) continue;
        a1 |= xb;
        jb[x] = j;
        pd[x] = pid[j];
      }
      if (!a1) return 0;
      uint64_t rep = 0, a2 = 0;
      for (uint64_t a = a1; a;) {
        const uint64_t xb = a & (~a + 1);
        const int64_t x = (int64_t)__builtin_ctzll(a);
        a ^= xb;
        const uint64_t pb = (uint64_t)1 << (uint64_t)pd[x];
        if (seenm[x] & pb) { rep |= pb; continue; }
        seenm[x] |= pb;
        const int64_t p = partner[jb[x]];
        if (p >= 0) { cur[x] = p; a2 |= xb; }
      }
      if (rep) {
        int64_t cnt = 0;
        while (rep && cnt < 3) {
          out[cnt] = (int64_t)__builtin_ctzll(rep);
          rep &= rep - 1;
          cnt += 1;
        }
        return cnt;
      }
      alive = a2;
    }
    return 0;
  }

  // ---- nonsimple_tracked ----
  int64_t nonsimple_tracked(const double* A, const double* wm,
                            const double* dBv, const uint8_t* paired,
                            const int64_t* partner, const int64_t* pj,
                            const double* phi, const int64_t* bit,
                            const int64_t* pid, int64_t* tp, int64_t ntp0,
                            int64_t n, int64_t* found, int64_t* cache,
                            uint8_t* have, int64_t* seen, double* ptr_eta) {
    int64_t P = 0;
    for (int64_t j = 0; j < n; ++j) if (bit[j] + 1 > P) P = bit[j] + 1;
    int64_t nm = (int64_t)1 << P;
    for (int64_t m = 0; m < nm; ++m) have[m] = 0;
    int64_t nf = 0;
    int64_t ntp = ntp0;
    for (int64_t x0 = 0; x0 < n; ++x0) {
      int64_t x = x0;
      int64_t mask = 0;
      int64_t ns = 0;
      for (int64_t rep_i = 0; rep_i < 16; ++rep_i) {
        if (!have[mask]) {
          pointer_column(A, wm, dBv, paired, partner, pj, phi, bit, mask,
                         1e-12, n, cache + mask * MAXS, ptr_eta);
          have[mask] = 1;
        }
        int64_t j = cache[mask * MAXS + x];
        if (j < 0) break;
        int64_t pdv = pid[j];
        bool rep = false;
        for (int64_t s = 0; s < ns; ++s) if (seen[s] == pdv) { rep = true; break; }
        if (rep) {
          bool intp = false;
          for (int64_t s = 0; s < ntp; ++s) if (tp[s] == pdv) { intp = true; break; }
          if (!intp) {
            found[nf] = pdv;
            nf += 1;
            tp[ntp] = pdv;
            ntp += 1;
          }
          break;
        }
        seen[ns] = pdv;
        ns += 1;
        int64_t b = bit[j];
        if (b >= 0) mask |= (int64_t)1 << b;
        int64_t p = partner[j];
        if (p < 0) break;
        x = p;
      }
      if (nf >= 3) break;
    }
    return nf;
  }

  // ---- find_pump_pairs ----
  int64_t find_pump_pairs(const double* A, const double* eta,
                          const double* dBv, const uint8_t* paired,
                          const int64_t* partner, const int64_t* pid,
                          const double* wm, const double* drop, int64_t* tp,
                          int64_t ntp0, int64_t n, int64_t* found,
                          double* cost, double* val, int64_t* seen,
                          double* negdrop) {
    for (int64_t x = 0; x < n; ++x) {
      for (int64_t j = 0; j < n; ++j) cost[x * MAXS + j] = A[x * MAXN + j] + eta[j];
      cost[x * MAXS + x] = INFV;
      if (paired[x]) cost[x * MAXS + partner[x]] = INFV;
    }
    for (int64_t x = 0; x < n; ++x) {
      double best = dBv[x];
      for (int64_t j = 0; j < n; ++j)
        if (cost[x * MAXS + j] < best) best = cost[x * MAXS + j];
      val[x] = best;
    }
    int64_t nf = 0;
    int64_t ntp = ntp0;
    for (int64_t x = 0; x < n; ++x) negdrop[x] = -drop[x];
    nb_argsort(negdrop, o1_, n);
    nb_argsort(val, o2_, n);
    int64_t m4 = n < 4 ? n : 4;
    int64_t m2 = n < 2 ? n : 2;
    int64_t ns_total = m4 + m2;
    for (int64_t si = 0; si < ns_total; ++si) {
      if (nf >= 4) break;
      int64_t x0 = si < m4 ? o1_[si] : o2_[si - m4];
      int64_t x = x0;
      int64_t nseen = 0;
      double heavy_w = -1.0;
      int64_t heavy_pid = -1;
      bool repeat = false;
      for (int64_t it = 0; it < n; ++it) {
        double best = INFV;
        int64_t j = 0;
        for (int64_t jj = 0; jj < n; ++jj) {
          if (cost[x * MAXS + jj] < best) { best = cost[x * MAXS + jj]; j = jj; }
        }
        if (dBv[x] <= best) break;
        int64_t pdv = pid[j];
        bool rep = false;
        for (int64_t s = 0; s < nseen; ++s) if (seen[s] == pdv) { rep = true; break; }
        if (rep) {
          bool intp = false;
          for (int64_t s = 0; s < ntp; ++s) if (tp[s] == pdv) { intp = true; break; }
          if (!intp) {
            found[nf] = pdv;
            nf += 1;
            tp[ntp] = pdv;
            ntp += 1;
          }
          repeat = true;
          break;
        }
        seen[nseen] = pdv;
        nseen += 1;
        int64_t p = partner[j];
        if (p >= 0 && wm[j] > heavy_w) { heavy_w = wm[j]; heavy_pid = pdv; }
        if (p < 0) break;
        x = p;
      }
      if ((!repeat) && drop[x0] > 1e-9 && heavy_pid >= 0) {
        bool intp = false;
        for (int64_t s = 0; s < ntp; ++s) if (tp[s] == heavy_pid) { intp = true; break; }
        if (!intp) {
          found[nf] = heavy_pid;
          nf += 1;
          tp[ntp] = heavy_pid;
          ntp += 1;
        }
      }
    }
    return nf;
  }

  // ---- exact solver ----
  double exact_f(const double* A, const double* wm, const double* dBv,
                 const int64_t* partner, const int64_t* bitp,
                 const int64_t* bitL, const double* phiM, int64_t x0,
                 int64_t S0, int64_t mtr0, MSlot* m,
                 int64_t nslot, int64_t gen, int64_t* cnt,
                 int64_t cap, uint64_t* logk, double* logv, int64_t n,
                 double* clst, int64_t* cjst, int64_t* fx, int64_t* fS,
                 int64_t* fmtr, double* fbest, int64_t* fnc, int64_t* fc,
                 int64_t* fsel) {
    const int64_t maxd = MAXS;
    int64_t slot;
    bool hit;
    memo_probe(m, nslot, gen,
               ((uint64_t)S0 << 6) | (uint64_t)x0, &slot, &hit);
    if (hit) return m[slot].val;
    int64_t sp = 0;
    fx[0] = x0; fS[0] = S0; fmtr[0] = mtr0; fc[0] = 0;
    int64_t x = x0, S = S0, mtr = mtr0;
    bool fresh = true;
    for (;;) {
      if (fresh) {
        double best = dBv[x];
        double* cl = clst + sp * MAXS;
        int64_t* cj = cjst + sp * MAXS;
        int64_t nc = 0;
        for (int64_t j = 0; j < n; ++j) {
          if (j == x) continue;
          int64_t b = bitp[j];
          if (b >= 0) {
            if ((S >> b) & 1) continue;
            int64_t tb = bitL[j];
            int64_t mt2 = tb >= 0 ? (mtr | ((int64_t)1 << tb)) : mtr;
            double lb = A[x * MAXN + j] - wm[j] + phiM[partner[j] * MAXNM + mt2];
            cl[nc] = lb;
            cj[nc] = j;
            nc += 1;
          } else {
            double v = A[x * MAXN + j] - wm[j];
            if (v < best) best = v;
          }
        }
        fbest[sp] = best;
        fnc[sp] = nc;
        fc[sp] = 0;
        fsel[sp] = 0;
        fresh = false;
      }
      int64_t f = sp;
      double* cl = clst + f * MAXS;
      int64_t* cj = cjst + f * MAXS;
      int64_t xf = fx[f];
      bool pushed = false;
      while (fc[f] < fnc[f]) {
        int64_t c = fc[f];
        // Lazy stable selection.  The frame builds its candidate list in
        // ascending-j order and the consumer walks it in ascending lb with
        // an early break -- and on this fixture it consumes 0.44 of the
        // 4.78 candidates it built, so the old eager insertion sort (a
        // serial read-modify-write chain across the whole scan) was almost
        // entirely wasted.  Selecting the c-th smallest on demand, as the
        // first STRICT minimum of the not-yet-selected suffix rotated into
        // place, leaves the suffix in its original relative order and so
        // reproduces the stable ascending sort element for element.
        if (c >= fsel[f]) {
          double bv = cl[c];
          int64_t bi = c;
          for (int64_t i = c + 1; i < fnc[f]; ++i)
            if (cl[i] < bv) { bv = cl[i]; bi = i; }
          if (bi != c) {
            const int64_t bjx = cj[bi];
            for (int64_t i = bi; i > c; --i) {
              cl[i] = cl[i - 1];
              cj[i] = cj[i - 1];
            }
            cl[c] = bv;
            cj[c] = bjx;
          }
          fsel[f] = c + 1;
        }
        if (cl[c] >= fbest[f]) break;
        int64_t j = cj[c];
        int64_t tb = bitL[j];
        int64_t mt2 = tb >= 0 ? (fmtr[f] | ((int64_t)1 << tb)) : fmtr[f];
        int64_t S2 = fS[f] | ((int64_t)1 << bitp[j]);
        int64_t x2 = partner[j];
        memo_probe(m, nslot, gen,
                   ((uint64_t)S2 << 6) | (uint64_t)x2, &slot, &hit);
        if (hit) {
          double sub = m[slot].val;
          if (sub == INFV) return INFV;
          double v = A[xf * MAXN + j] - wm[j] + sub;
          if (v < fbest[f]) fbest[f] = v;
          fc[f] += 1;
          continue;
        }
        if (sp + 1 >= maxd) return INFV;
        sp += 1;
        fx[sp] = x2; fS[sp] = S2; fmtr[sp] = mt2;
        x = x2; S = S2; mtr = mt2;
        fresh = true;
        pushed = true;
        break;
      }
      if (pushed) continue;
      if (cnt[0] >= cap) return INFV;
      uint64_t key = ((uint64_t)fS[f] << 6) | (uint64_t)fx[f];
      memo_probe(m, nslot, gen, key, &slot, &hit);
      m[slot].key = key;
      m[slot].val = fbest[f];
      m[slot].gen = gen;
      logk[cnt[0]] = key;
      logv[cnt[0]] = fbest[f];
      cnt[0] += 1;
      double val = fbest[f];
      sp -= 1;
      if (sp < 0) return val;
      if (val == INFV) return INFV;
      int64_t j = cjst[sp * MAXS + fc[sp]];
      double v = A[fx[sp] * MAXN + j] - wm[j] + val;
      if (v < fbest[sp]) fbest[sp] = v;
      fc[sp] += 1;
    }
  }

  int exact_g0(const double* A, const double* wm, const double* dBv,
               const int64_t* partner, const int64_t* bitp,
               const int64_t* bitL, const double* phiM, MSlot* m,
               int64_t nslot, int64_t gen,
               int64_t* cnt, int64_t cap, double* g0, uint64_t* logk,
               double* logv, int64_t n, double* clst, int64_t* cjst,
               int64_t* fx, int64_t* fS, int64_t* fmtr, double* fbest,
               int64_t* fnc, int64_t* fc, int64_t* fsel) {
    for (int64_t j = 0; j < n; ++j) {
      int64_t p = partner[j];
      if (p < 0) {
        g0[j] = -wm[j];
      } else {
        int64_t b = bitp[j];
        int64_t tb = bitL[j];
        int64_t mt0 = tb >= 0 ? ((int64_t)1 << tb) : 0;
        double f = exact_f(A, wm, dBv, partner, bitp, bitL, phiM, p,
                           (int64_t)1 << b, mt0, m, nslot, gen, cnt,
                           cap, logk, logv, n, clst, cjst, fx, fS, fmtr,
                           fbest, fnc, fc, fsel);
        if (f == INFV) return 1;
        g0[j] = -wm[j] + f;
      }
    }
    return 0;
  }

  // ---- chain_extract ----
  // returns nent; term/ok via out params
  int64_t chain_extract(const double* A, const double* wm, const double* dBv,
                        const int64_t* partner, const int64_t* bitp,
                        const MSlot* m, int64_t nslot, int64_t gen,
                        int64_t x, int64_t S, int64_t* ent, int64_t n,
                        int* term, bool* ok) {
    int64_t nent = 0;
    for (int64_t iter = 0; iter < n + 1; ++iter) {
      uint64_t key = ((uint64_t)S << 6) | (uint64_t)x;
      double fval;
      if (!memo_get(m, nslot, gen, key, &fval)) {
        *term = 0; *ok = false; return nent;
      }
      if (fval == dBv[x]) { *term = 0; *ok = true; return nent; }
      bool moved = false;
      for (int64_t j = 0; j < n; ++j) {
        if (j == x) continue;
        int64_t b = bitp[j];
        if (b < 0) {
          if (A[x * MAXN + j] - wm[j] == fval) {
            ent[nent] = j;
            nent += 1;
            *term = 1; *ok = true;
            return nent;
          }
        } else if (((S >> b) & 1) == 0) {
          uint64_t k2 = ((uint64_t)(S | ((int64_t)1 << b)) << 6)
                        | (uint64_t)partner[j];
          double f2;
          bool f2ok = memo_get(m, nslot, gen, k2, &f2);
          if (f2ok && A[x * MAXN + j] - wm[j] + f2 == fval) {
            ent[nent] = j;
            nent += 1;
            S |= (int64_t)1 << b;
            x = partner[j];
            moved = true;
            break;
          }
        }
      }
      if (!moved) { *term = 0; *ok = false; return nent; }
    }
    *term = 0; *ok = false;
    return nent;
  }

  // ---- parent_md ----
  int64_t parent_md(const int64_t* D, const int64_t* partner, int64_t n,
                    const uint8_t* skip, int64_t* buf) {
    int64_t c = 0;
    for (int64_t i = 0; i < n; ++i) {
      if (skip[i]) continue;
      int64_t p = partner[i];
      if (p < 0) {
        buf[c * 2 + 0] = D[i];
        buf[c * 2 + 1] = -1;
        c += 1;
      } else if (i < p && !skip[p]) {
        buf[c * 2 + 0] = D[i];
        buf[c * 2 + 1] = D[p];
        c += 1;
      }
    }
    return c;
  }

  // ---- pair_weight ----
  double pair_weight(const int64_t* md, int64_t nmd, double* vals) {
    for (int64_t i = 0; i < nmd; ++i) {
      int64_t b = md[i * 2 + 1];
      vals[i] = (b == -1) ? T_[md[i * 2] * Tn + BND]
                          : T_[md[i * 2] * Tn + (b > 0 ? b : 0)];
    }
    return pairwise_sum(vals, 0, nmd);
  }

  // ---- exact_child_pairing ----
  int64_t exact_child_pairing(const double* A, const double* wm,
                              const double* dBv, const int64_t* partner,
                              const int64_t* bitp, const int64_t* D,
                              int64_t n, const double* g0, int64_t khid,
                              int64_t node, double v_rel, const MSlot* m,
                              int64_t nslot, int64_t gen, int64_t* ent,
                              uint8_t* skip, int64_t* md, bool* ok_out) {
    const double tol = 1e-7;
    int64_t i = ss_left(D, n, node);
    if (i < n && D[i] == node) {
      // ---- removal ----
      if (std::fabs(g0[i] - v_rel) > tol) { *ok_out = false; return 0; }
      for (int64_t t = 0; t < n; ++t) skip[t] = 0;
      int64_t p = partner[i];
      if (p < 0) {
        skip[i] = 1;
        *ok_out = true;
        return parent_md(D, partner, n, skip, md);
      }
      int term;
      bool ok;
      int64_t nent = chain_extract(A, wm, dBv, partner, bitp, m,
                                   nslot, gen, p, (int64_t)1 << bitp[i], ent,
                                   n, &term, &ok);
      if (!ok) { *ok_out = false; return 0; }
      skip[i] = 1;
      for (int64_t e = 0; e < nent; ++e) {
        int64_t j = ent[e];
        skip[j] = 1;
        int64_t q = partner[j];
        if (q >= 0) skip[q] = 1;
      }
      int64_t c = parent_md(D, partner, n, skip, md);
      int64_t prev = D[p];
      bool has_prev = true;
      for (int64_t e = 0; e < nent; ++e) {
        int64_t j = ent[e];
        md[c * 2 + 0] = prev;
        md[c * 2 + 1] = D[j];
        c += 1;
        int64_t q = partner[j];
        if (q >= 0) prev = D[q];
        else has_prev = false;
      }
      if (term == 0 && has_prev) {
        md[c * 2 + 0] = prev;
        md[c * 2 + 1] = -1;
        c += 1;
      }
      *ok_out = true;
      return c;
    }
    // ---- addition ----
    const double* Tk = &THid_[khid * Tn];
    double best = INFV;
    int64_t jm = 0;
    for (int64_t j = 0; j < n; ++j) {
      double u = Tk[D[j]] + g0[j];
      if (u < best) { best = u; jm = j; }
    }
    double dHB = THB_[khid];
    for (int64_t t = 0; t < n; ++t) skip[t] = 0;
    if (dHB <= best) {
      if (std::fabs(dHB - v_rel) > tol) { *ok_out = false; return 0; }
      int64_t c = parent_md(D, partner, n, skip, md);
      md[c * 2 + 0] = node;
      md[c * 2 + 1] = -1;
      *ok_out = true;
      return c + 1;
    }
    double dHjm = Tk[D[jm]];
    if (std::fabs(best - v_rel) > tol || !std::isfinite(dHjm)) {
      *ok_out = false;
      return 0;
    }
    int64_t j = jm;
    int64_t p = partner[j];
    if (p < 0) {
      skip[j] = 1;
      int64_t c = parent_md(D, partner, n, skip, md);
      md[c * 2 + 0] = node;
      md[c * 2 + 1] = D[j];
      *ok_out = true;
      return c + 1;
    }
    int term;
    bool ok;
    int64_t nent = chain_extract(A, wm, dBv, partner, bitp, m, nslot,
                                 gen, p, (int64_t)1 << bitp[j], ent, n,
                                 &term, &ok);
    if (!ok) { *ok_out = false; return 0; }
    skip[j] = 1;
    skip[p] = 1;
    for (int64_t e = 0; e < nent; ++e) {
      int64_t jj = ent[e];
      skip[jj] = 1;
      int64_t q = partner[jj];
      if (q >= 0) skip[q] = 1;
    }
    int64_t c = parent_md(D, partner, n, skip, md);
    md[c * 2 + 0] = node;
    md[c * 2 + 1] = D[j];
    c += 1;
    int64_t prev = D[p];
    bool has_prev = true;
    for (int64_t e = 0; e < nent; ++e) {
      int64_t jj = ent[e];
      md[c * 2 + 0] = prev;
      md[c * 2 + 1] = D[jj];
      c += 1;
      int64_t q = partner[jj];
      if (q >= 0) prev = D[q];
      else has_prev = false;
    }
    if (term == 0 && has_prev) {
      md[c * 2 + 0] = prev;
      md[c * 2 + 1] = -1;
      c += 1;
    }
    *ok_out = true;
    return c;
  }

  // ---- split_on_off (from the sorted defect list) ----
  void split_on_off(const int64_t* D, int64_t n, int64_t* on_idx,
                    int64_t* off_idx, int64_t* n_on, int64_t* n_off) {
    int64_t no = 0, nf = 0, p = 0;
    for (int64_t k = 0; k < H; ++k) {
      int64_t h = hid_[k];
      while (p < n && D[p] < h) p += 1;
      if (p < n && D[p] == h) { on_idx[no] = k; no += 1; }
      else { off_idx[nf] = k; nf += 1; }
    }
    *n_on = no;
    *n_off = nf;
  }

  int64_t toggle_D(const int64_t* Ds, int64_t ns, int64_t node, int64_t* Dd,
                   int64_t ddcap) {
    int64_t i = ss_left(Ds, ns, node);
    if (i >= ns || Ds[i] != node) {
      if (ns >= ddcap) return -1;
    }
    if (i < ns && Ds[i] == node) {
      for (int64_t t = 0; t < i; ++t) Dd[t] = Ds[t];
      for (int64_t t = i + 1; t < ns; ++t) Dd[t - 1] = Ds[t];
      return ns - 1;
    }
    for (int64_t t = 0; t < i; ++t) Dd[t] = Ds[t];
    Dd[i] = node;
    for (int64_t t = i; t < ns; ++t) Dd[t + 1] = Ds[t];
    return ns + 1;
  }

  // ---- do_walk ----
  int do_walk(const double* A, const double* base_cost, const double* dBv,
              const double* wm, const int64_t* pj, const int64_t* pid,
              const uint8_t* paired, int64_t n, const int64_t* tracked,
              int64_t ntr, int64_t Kk, bool allow, int64_t* bitL,
              double* phiM, double* etaL, bool* conv_out, int64_t* nm_out) {
    for (int64_t j = 0; j < n; ++j) bitL[j] = -1;
    if (n == 0) { *conv_out = true; *nm_out = 1; return V4_OK; }
    if (ntr == 0) {
      bool conv = walk0(base_cost, dBv, wm, pj, paired, Kk, allow, n,
                        sF(_R_PHI), etaL, sF(_R_DROP), sF(_R_ETA),
                        sF(_R_DNEW));
      double* phi = sF(_R_PHI);
      for (int64_t x = 0; x < n; ++x) phiM[x * MAXNM + 0] = phi[x];
      *conv_out = conv;
      *nm_out = 1;
      return V4_OK;
    }
    for (int64_t b = 0; b < ntr; ++b) {
      int64_t pv = pid[tracked[b]];
      for (int64_t j = 0; j < n; ++j) if (pid[j] == pv) bitL[j] = b;
    }
    int64_t nm = (int64_t)1 << ntr;
    if (nm > MAXNM) { *conv_out = false; *nm_out = nm; return V4_BAIL_MASK; }
    bool conv = walk_masked(base_cost, dBv, wm, pj, paired, bitL, ntr, Kk, n,
                            s2F(_R2_PHIW), etaL, sF(_R_DROP), phiM,
                            sF(_R_ETAROW), sF(_R_PHIN), sI(_R_PC),
                            sI(_R_ORDER));
    *conv_out = conv;
    *nm_out = nm;
    return V4_OK;
  }

  // ---- build_ctx ----
  int build_ctx(int64_t cs, const int64_t* Dsrc, int64_t n, const int64_t* md,
                int64_t nmd, double w_base) {
    if (n > MAXN || n >= 64) return V4_BAIL_N;
    int64_t* D = ctxI(cs, _X_D);
    int64_t* partner = ctxI(cs, _X_PARTNER);
    int64_t* pj = ctxI(cs, _X_PJ);
    int64_t* pid = ctxI(cs, _X_PID);
    int64_t* bitL = ctxI(cs, _X_BITL);
    uint8_t* paired = ctxB(cs);
    double* wm = ctxF(cs, _X_WM);
    double* dBv = ctxF(cs, _X_DBV);
    double* eta3 = ctxF(cs, _X_ETA3);
    double* etaL = ctxF(cs, _X_ETAL);
    double* A = ctxA(cs);
    double* phiM = ctxPhiM(cs);
    for (int64_t i = 0; i < n; ++i) D[i] = Dsrc[i];
    for (int64_t i = 0; i < n; ++i) partner[i] = -1;
    for (int64_t r = 0; r < nmd; ++r) {
      int64_t b = md[r * 2 + 1];
      if (b == -1) continue;
      int64_t ia = ss_left(D, n, md[r * 2 + 0]);
      int64_t ib = ss_left(D, n, b);
      if (ia >= n || ib >= n || D[ia] != md[r * 2 + 0] || D[ib] != b)
        return V4_BAIL_HINT;
      partner[ia] = ib;
      partner[ib] = ia;
    }
    for (int64_t i = 0; i < n; ++i) paired[i] = partner[i] >= 0 ? 1 : 0;
    double* base_cost = s2F(_R2_BASECOST);
    ctx_build(D, n, partner, A, base_cost, dBv, wm, eta3, pj, pid);
    cx_sf[cs] = w_base;
    cx_si[cs * _NCXSI + _S_N] = n;
    cx_si[cs * _NCXSI + _S_XOK] = 0;
    cx_si[cs * _NCXSI + _S_MCNT] = 0;
    int64_t* tracked = sI(_R_TRACKED);
    int64_t* used = sI(_R_USED);
    int64_t* newp = sI(_R_NEWP);
    int64_t* tp = sI(_R_TP);
    int64_t ntr = 0, nused = 0;
    bool aborted = false, conv = true;
    int64_t nm = 1;
    for (int64_t _try = 0; _try < 8; ++_try) {
      bool allow = (_try == 0);
      int st = do_walk(A, base_cost, dBv, wm, pj, pid, paired, n, tracked,
                       ntr, K, allow, bitL, phiM, etaL, &conv, &nm);
      if (st != V4_OK) return st;
      nused = ntr;
      for (int64_t t = 0; t < ntr; ++t) used[t] = tracked[t];
      aborted = allow && (!conv);
      if (n == 0) break;
      int64_t nnew;
      if (!conv) {
        for (int64_t t = 0; t < ntr; ++t) tp[t] = pid[tracked[t]];
        nnew = find_pump_pairs(A, etaL, dBv, paired, partner, pid, wm,
                               sF(_R_DROP), tp, ntr, n, newp,
                               s2F(_R2_FPPCOST), sF(_R_VAL), sI(_R_SEEN),
                               sF(_R_NEGDROP));
      } else if (ntr == 0) {
        pointer_column(A, wm, dBv, paired, partner, pj, phiM, bitL, 0, 1e-12,
                       n, sI(_R_NXT), sF(_R_ETA));
        nnew = nonsimple_fast(sI(_R_NXT), pid, partner, n, newp, sI(_R_CUR),
                              sI(_R_PD), sI(_R_JB), nsf_seen_.data());
      } else {
        for (int64_t t = 0; t < ntr; ++t) tp[t] = pid[tracked[t]];
        nnew = nonsimple_tracked(A, wm, dBv, paired, partner, pj, phiM, bitL,
                                 pid, tp, ntr, n, newp, s2I(_R2_NSCACHE),
                                 sB(_R_HAVE), sI(_R_SEEN), sF(_R_ETA));
      }
      int64_t cap = track_cap;
      if ((!conv) && cap < 8) cap = 8;
      if (nnew == 0 || ntr >= cap) break;
      for (int64_t t = 0; t < nnew; ++t) {
        if (ntr >= cap) break;
        tracked[ntr] = newp[t];
        ntr += 1;
      }
    }
    if (aborted && n > 0) {
      int st = do_walk(A, base_cost, dBv, wm, pj, pid, paired, n, used, nused,
                       K, false, bitL, phiM, etaL, &conv, &nm);
      if (st != V4_OK) return st;
    }
    if (n > 0 && (!conv)) {
      int st = do_walk(A, base_cost, dBv, wm, pj, pid, paired, n, used, nused,
                       4 * K, false, bitL, phiM, etaL, &conv, &nm);
      if (st != V4_OK) return st;
    }
    cx_si[cs * _NCXSI + _S_CONV] = ((n > 0) ? conv : true) ? 1 : 0;
    cx_si[cs * _NCXSI + _S_NM] = nm;
    return V4_OK;
  }

  // ---- solve_exact ----
  bool solve_exact(int64_t cs) {
    int64_t n = cx_si[cs * _NCXSI + _S_N];
    if (cx_si[cs * _NCXSI + _S_CONV] == 0 || n <= 0 || n >= 64) return false;
    int64_t* partner = ctxI(cs, _X_PARTNER);
    int64_t* bitp = ctxI(cs, _X_BITP);
    int64_t npair = 0;
    for (int64_t i = 0; i < n; ++i) {
      bitp[i] = -1;
      if (partner[i] > i) npair += 1;
    }
    if (npair > 57) return false;
    int64_t b = 0;
    for (int64_t i = 0; i < n; ++i) {
      if (partner[i] > i) {
        bitp[i] = b;
        bitp[partner[i]] = b;
        b += 1;
      }
    }
    int64_t total = MTINY + NSMALL;
    int64_t ns0 = total - NSMALL;
    for (int tier = 0; tier < 2; ++tier) {
      MSlot* m;
      int64_t nslot, cap;
      if (tier == 0) {
        m = mem_all.data();
        nslot = ns0;
        cap = ns0 / 2;
      } else {
        m = mem_all.data() + ns0;
        nslot = NSMALL;
        cap = NSMALL / 2;
      }
      if (cap > MEMOCAP) cap = MEMOCAP;
      state[0] += 1;
      state[2] = 0;
      int st = exact_g0(ctxA(cs), ctxF(cs, _X_WM), ctxF(cs, _X_DBV), partner,
                        bitp, ctxI(cs, _X_BITL), ctxPhiM(cs), m,
                        nslot, state[0], &state[2], cap, ctxF(cs, _X_G0),
                        &cx_mlogk[(size_t)cs * MEMOCAP],
                        &cx_mlogv[(size_t)cs * MEMOCAP], n, s2F(_R2_CLST),
                        s2I(_R2_CJST), sI(_R_FX), sI(_R_FS), sI(_R_FMTR),
                        sF(_R_FBEST), sI(_R_FNC), sI(_R_FC), sI(_R_FSEL));
      if (st == 0) {
        cx_si[cs * _NCXSI + _S_XOK] = 1;
        cx_si[cs * _NCXSI + _S_MCNT] = state[2];
        cx_si[cs * _NCXSI + _S_TIER] = tier;
        return true;
      }
    }
    return false;
  }

  // exact_add_values with scan_bounds' dH gather fused in.  Four
  // deviations from the numba kernel's loop shape, all bit-neutral:
  //   * the min runs j-outer / i-inner over the node-major transpose, so
  //     the memory sweep is contiguous and vectorizes;
  //   * it evaluates ALL H hidden indices rather than just off_idx.  The
  //     on_idx entries of L/U are unconditionally overwritten by the
  //     caller's on-token loop immediately afterwards, so their values
  //     here cannot reach a result -- and dropping the off_idx
  //     indirection is what makes the inner loop contiguous;
  //   * the THB seed is folded into the FIRST column block and the
  //     `w_base +` is folded into the LAST one, so the two extra
  //     168-double passes over U (one store, one read-modify-write) are
  //     gone;
  //   * the columns are consumed in groups of up to 4 to the end rather
  //     than "groups of 4 then singles", which costs one U round trip
  //     per group instead of one per column.
  // The last two are safe because the fold is a pure minimum: every
  // candidate value c[t][i] + q[t] is formed by the same two operations
  // in the same order, and `if (v < b) b = v` never lets a NaN in, so
  // the running b is the minimum of the same multiset however it is
  // bracketed.  w_base is then added to that minimum exactly once.
  template <int NB, bool FIRST, bool LAST>
  inline void cv_block(double* __restrict U, const double* __restrict thb,
                       const double* const* c, const double* q,
                       double w_base) {
    const double* __restrict c0 = c[0];
    const double* __restrict c1 = c[NB > 1 ? 1 : 0];
    const double* __restrict c2 = c[NB > 2 ? 2 : 0];
    const double* __restrict c3 = c[NB > 3 ? 3 : 0];
    const double q0 = q[0], q1 = q[NB > 1 ? 1 : 0],
                 q2 = q[NB > 2 ? 2 : 0], q3 = q[NB > 3 ? 3 : 0];
    for (int64_t i = 0; i < H; ++i) {
      double b = FIRST ? thb[i] : U[i];
      double v = c0[i] + q0; if (v < b) b = v;
      if (NB > 1) { v = c1[i] + q1; if (v < b) b = v; }
      if (NB > 2) { v = c2[i] + q2; if (v < b) b = v; }
      if (NB > 3) { v = c3[i] + q3; if (v < b) b = v; }
      U[i] = LAST ? w_base + b : b;
    }
  }

  void class_values(const int64_t* D, int64_t n, const double* g0,
                    double w_base, int64_t m) {
    double* __restrict U = &Uc_[m * H];
    const double* thb = THB_.data();
    const double* c[4];
    double q[4];
    for (int64_t j = 0; j < n;) {
      const int64_t nb = (n - j) > 4 ? 4 : (n - j);
      for (int64_t t = 0; t < nb; ++t) {
        c[t] = &THidT_[(size_t)D[j + t] * H];
        q[t] = g0[j + t];
      }
      const int sel = (int)((nb - 1) * 4 + (j == 0 ? 2 : 0)
                            + (j + nb == n ? 1 : 0));
      switch (sel) {
        case 0: cv_block<1, false, false>(U, thb, c, q, w_base); break;
        case 1: cv_block<1, false, true>(U, thb, c, q, w_base); break;
        case 2: cv_block<1, true, false>(U, thb, c, q, w_base); break;
        case 3: cv_block<1, true, true>(U, thb, c, q, w_base); break;
        case 4: cv_block<2, false, false>(U, thb, c, q, w_base); break;
        case 5: cv_block<2, false, true>(U, thb, c, q, w_base); break;
        case 6: cv_block<2, true, false>(U, thb, c, q, w_base); break;
        case 7: cv_block<2, true, true>(U, thb, c, q, w_base); break;
        case 8: cv_block<3, false, false>(U, thb, c, q, w_base); break;
        case 9: cv_block<3, false, true>(U, thb, c, q, w_base); break;
        case 10: cv_block<3, true, false>(U, thb, c, q, w_base); break;
        case 11: cv_block<3, true, true>(U, thb, c, q, w_base); break;
        case 12: cv_block<4, false, false>(U, thb, c, q, w_base); break;
        case 13: cv_block<4, false, true>(U, thb, c, q, w_base); break;
        case 14: cv_block<4, true, false>(U, thb, c, q, w_base); break;
        case 15: cv_block<4, true, true>(U, thb, c, q, w_base); break;
        default: break;
      }
      j += nb;
    }
  }

  // scan_bounds' n == 0 branch; only reached with n_on == 0, so every
  // hidden index is an off index.
  void class_values_empty(double w_base, int64_t m) {
    double* U = &Uc_[m * H];
    for (int64_t i = 0; i < H; ++i) U[i] = w_base + THB_[i];
  }

  // epi_mode_ selects the epilogue; EPI_CHAIN (default) is bitwise.
  void epilogue(int64_t nseen, double* tstar_out, double* R_out) {
    epi_dispatch(swp_.data(), nseen, epi_run_, tstar_out, R_out);
  }

  // -----------------------------------------------------------------------
  // v4_body
  // -----------------------------------------------------------------------
  int body() {
    out_rounds = 0;
    out_nseen = 0;
    out_nexact = 0;
    out_bailround = 0;
    const uint8_t* det0 = det0_.data();
    if (det0[obs]) return V4_BAIL_OBS;
    int64_t* on_idx = hI(_H_ON);
    int64_t* off_idx = hI(_H_OFF);
    int64_t* cand = hI(_H_CAND);
    int64_t* sortp = hI(_H_SORT);
    int64_t* childk = hI(_H_CHILD);
    int64_t* stkl = hI(_H_STKL);
    int64_t* stkr = hI(_H_STKR);
    int64_t* stkd = hI(_H_STKD);
    double* tU = hF(_H_TU);
    double* candv = hF(_H_CV);
    int64_t* dtmp = sI(_R_DTMP);

    // ---- seen table (root) ----
    tgen_ += 1;
    if ((tgen_ >> 32) != 0) {          // 2^32 shots: restamp, never in-run
      std::fill(ndtab.begin(), ndtab.end(), (uint64_t)0);
      tgen_ = 1;
    }
    // The record is sparse (a handful of fired detectors out of BND=326),
    // so both root scans are driven off one word-at-a-time sweep that
    // skips eight all-zero bytes at a time: nd_D collects the fired
    // detectors in ascending order, and each one sets its own key bit via
    // the khid_ inverse instead of probing det0 at all H hidden indices.
    uint64_t* kw = &kwbuf[0];
    for (int64_t w = 0; w < nw; ++w) kw[w] = 0;
    int64_t nD = 0;
    {
      const int32_t* __restrict kh = khid_.data();
      int64_t d = 0;
      for (; d + 8 <= BND; d += 8) {
        uint64_t v;
        std::memcpy(&v, det0 + d, 8);
        if (!v) continue;
        for (int64_t t = 0; t < 8; ++t) {
          if (!det0[d + t]) continue;
          if (nD >= MAXN) return V4_BAIL_N;
          nd_D[nD] = d + t;
          nD += 1;
          const int32_t k = kh[d + t];
          if (k >= 0) kw[k >> 6] |= (uint64_t)1 << (uint64_t)(k & 63);
        }
      }
      for (; d < BND; ++d) {
        if (!det0[d]) continue;
        if (nD >= MAXN) return V4_BAIL_N;
        nd_D[nD] = d;
        nD += 1;
        const int32_t k = kh[d];
        if (k >= 0) kw[k >> 6] |= (uint64_t)1 << (uint64_t)(k & 63);
      }
    }
    sref_[0] = -1;                       // the root's key is nd_keyw[0]
    swp_[0] = w0_[0];
    swp_[1] = w0_[1];
    sep_[0] = 1;
    sep_[1] = 1;
    int64_t nseen = 1;

    // ---- node table (root) ----
    for (int64_t w = 0; w < nw; ++w) nd_keyw[w] = kw[w];
    nd_meta[_N_ND] = nD;
    nd_meta[_N_RIDX] = 0;
    nd_meta[_N_SCAN] = 0;
    nd_hi[0 * 6 + 0 * 3 + 0] = _T_M;
    nd_hi[0 * 6 + 1 * 3 + 0] = _T_M;
    {
      Probe pr = table_find(ndtab.data(), (uint64_t)ntab - 1,
                            nd_keyw.data(), kw);
      ndtab[pr.slot] = slot_word(pr.fp, 0);
    }
    int64_t nnode = 1;

    // ---- queue ----
    double t_root = w0_[0] > w0_[1] ? w0_[0] : w0_[1];
    double best_t = t_root;
    double best_g = w0_[0];
    if (w0_[1] < best_g) best_g = w0_[1];
    hp_f[0] = t_root;
    hp_f[1] = t_root;
    hp_i[0] = 0; hp_i[1] = 0; hp_i[2] = 0; hp_i[3] = 1;
    int64_t nq = 1;
    int64_t cnt = 0;
    int64_t rounds = 0;
    int64_t stale = 0;
    int64_t nexact = 0;

    while (rounds < max_rounds + 4) {
      int64_t bi = -1;
      for (int64_t i = 0; i < nq; ++i) {
        if (hp_i[i * 4 + 3]) {
          if (bi < 0 || hp_f[i * 2] < hp_f[bi * 2] ||
              (hp_f[i * 2] == hp_f[bi * 2] &&
               hp_i[i * 4] < hp_i[bi * 4]))
            bi = i;
        }
      }
      if (bi < 0) break;
      hp_i[bi * 4 + 3] = 0;
      int64_t nodei = hp_i[bi * 4 + 1];
      int64_t depth = hp_i[bi * 4 + 2];
      double t_parent = hp_f[bi * 2 + 1];
      if (nd_meta[nodei * 3 + _N_SCAN]) continue;
      nd_meta[nodei * 3 + _N_SCAN] = 1;
      scan_node_[rounds] = nodei;
      rounds += 1;
      out_bailround = rounds;
      if (2 * rounds > MAXCTX) return V4_BAIL_CTX;
      int64_t ridx = nd_meta[nodei * 3 + _N_RIDX];
      int64_t nD0 = nd_meta[nodei * 3 + _N_ND];
      int64_t ctx0 = 2 * (rounds - 1);

      // ---- the two class contexts ----
      for (int64_t m = 0; m < 2; ++m) {
        int64_t cs = ctx0 + m;
        int64_t nn;
        if (m == 0) {
          nn = nD0;
          for (int64_t t = 0; t < nn; ++t) dtmp[t] = nd_D[nodei * MAXN + t];
        } else {
          nn = nD0 + 1;
          dtmp[nD0] = obs;
        }
        if (nn > MAXN) return V4_BAIL_N;
        int64_t tag = nd_hi[(nodei * 2 + m) * 3 + 0];
        int64_t nmd;
        if (tag == _T_NONE || tag == _T_R) return V4_BAIL_HINT;
        if (tag == _T_M) {
          const int64_t* src = (m == 0) ? rmd0_.data() : rmd1_.data();
          nmd = (m == 0) ? nrmd0_ : nrmd1_;
          if (nmd > SCRW) return V4_BAIL_HINT;
          for (int64_t r = 0; r < nmd; ++r) {
            mdbuf[r * 2 + 0] = src[r * 2 + 0];
            mdbuf[r * 2 + 1] = src[r * 2 + 1];
          }
        } else {
          int64_t pcs = nd_hi[(nodei * 2 + m) * 3 + 1];
          int64_t kk = nd_hi[(nodei * 2 + m) * 3 + 2];
          double vrel = nd_hf[nodei * 2 + m];
          int64_t pn = cx_si[pcs * _NCXSI + _S_N];
          if (tag == _T_C) {
            if (pn != 0) return V4_BAIL_HINT;
            if (std::fabs(THB_[kk] - vrel) > 1e-7) return V4_BAIL_HINT;
            mdbuf[0] = hid_[kk];
            mdbuf[1] = -1;
            nmd = 1;
          } else {
            int64_t total = MTINY + NSMALL;
            int64_t ns0 = total - NSMALL;
            MSlot* mm;
            int64_t nslot;
            if (cx_si[pcs * _NCXSI + _S_TIER] == 0) {
              mm = mem_all.data();
              nslot = ns0;
            } else {
              mm = mem_all.data() + ns0;
              nslot = NSMALL;
            }
            state[0] += 1;
            memo_load(&cx_mlogk[(size_t)pcs * MEMOCAP],
                      &cx_mlogv[(size_t)pcs * MEMOCAP],
                      cx_si[pcs * _NCXSI + _S_MCNT], mm, nslot,
                      state[0]);
            bool ok;
            nmd = exact_child_pairing(
                ctxA(pcs), ctxF(pcs, _X_WM), ctxF(pcs, _X_DBV),
                ctxI(pcs, _X_PARTNER), ctxI(pcs, _X_BITP), ctxI(pcs, _X_D),
                pn, ctxF(pcs, _X_G0), kk, hid_[kk], vrel, mm,
                nslot, state[0], sI(_R_ENT), sB(_R_SKIP), mdbuf.data(), &ok);
            if (!ok) return V4_BAIL_HINT;
          }
        }
        double w;
        if (nmd) w = pair_weight(mdbuf.data(), nmd, sF(_R_VALS));
        else w = 0.0;
        if (tag != _T_M) {
          if (sep_[ridx * 2 + m] &&
              std::fabs(w - swp_[ridx * 2 + m]) > 1e-6)
            return V4_BAIL_STALE;
        }
        int st = build_ctx(cs, dtmp, nn, mdbuf.data(), nmd, w);
        if (st != V4_OK) return st;
      }

      // ---- _scan ----
      int64_t n_on, n_off;
      split_on_off(&nd_D[nodei * MAXN], nD0, on_idx, off_idx, &n_on, &n_off);
      for (int64_t m = 0; m < 2; ++m) {
        int64_t cs = ctx0 + m;
        int64_t n = cx_si[cs * _NCXSI + _S_N];
        double wb = cx_sf[cs];
        if (n == 0) {
          if (n_on) return V4_BAIL_NOTEXACT;
          class_values_empty(wb, m);
          continue;
        }
        if (cx_si[cs * _NCXSI + _S_CONV] == 0) return V4_BAIL_NONCONV;
        if (!solve_exact(cs)) return V4_BAIL_SOLVER;
        nexact += 1;
        class_values(ctxI(cs, _X_D), n, ctxF(cs, _X_G0), wb, m);
        if (n_on) {
          const int64_t* Dc = ctxI(cs, _X_D);
          const double* g0 = ctxF(cs, _X_G0);
          for (int64_t tt = 0; tt < n_on; ++tt) {
            int64_t i = on_idx[tt];
            int64_t idx = ss_left(Dc, n, hid_[i]);
            Uc_[m * H + i] = wb + g0[idx];
          }
        }
      }
      const double* U0 = &Uc_[0];
      const double* U1 = &Uc_[H];
      // ---- tiers A / A' / B (tL == tU here, see the Uc_ comment) ----
      // One pass where the port had six.  Fused, in order:
      //   * ex[k, m] == isfinite(U[k, m]) -- a single false bails and emits
      //     nothing, so past this point exm is the constant all-ones array
      //     stamped at construction;
      //   * tU[k] = max(U0[k], U1[k]);
      //   * mn = min tU and kbest = its FIRST index (the separate mn and
      //     kbest scans were the same first-strict-minimum scan);
      //   * the two column minima are dropped outright: they only fed
      //     best_g, which nothing ever reads.
      double mn = INFV;
      int64_t kbest = 0;
      {
        bool allex = true;
        for (int64_t k = 0; k < H; ++k) {
          const double a = U0[k], b = U1[k];
          allex = allex && std::isfinite(a) && std::isfinite(b);
          const double t = a > b ? a : b;
          tU[k] = t;
          if (t < mn) mn = t;
        }
        if (!allex) return V4_BAIL_NOTEXACT;
        while (tU[kbest] != mn) kbest += 1;   // first strict minimum
      }
      if (mn < best_t) best_t = mn;
      // tU[kbest] == mn and best_t <= mn after the update above, so
      // `tU[kbest] < best_t - 1e-12` is unreachable: stale counts rounds.
      stale += 1;
      // ---- seen merge ----
      if (nseen + H > ECAP) return V4_BAIL_SEEN;
      nseen = seen_merge(nseen, rounds - 1, &nd_keyw[nodei * nw], U0, U1,
                         exm.data());
      // ---- children ----
      const int32_t* __restrict rsl = &rslots_[(rounds - 1) * H];
      int64_t nch = 0;
      if (depth + 1 < max_depth) {
        int64_t ncand = 0;
        double thr = t_parent + 1e-12;
        for (int64_t k = 0; k < H; ++k) {
          if (tU[k] <= thr) { cand[ncand] = k; ncand += 1; }
        }
        if (ncand) {
          for (int64_t i = 0; i < ncand; ++i) {
            candv[i] = tU[cand[i]];
            sortp[i] = i;
          }
          npy_argsort(candv, sortp, ncand, stkl, stkr, stkd);
          int64_t take = ncand < 10 ? ncand : 10;
          for (int64_t i = 0; i < take; ++i) {
            childk[nch] = cand[sortp[i]];
            nch += 1;
          }
        }
      }
      bool inch = false;
      for (int64_t i = 0; i < nch; ++i) if (childk[i] == kbest) { inch = true; break; }
      if ((!inch) && stale <= tol_steps) { childk[nch] = kbest; nch += 1; }
      for (int64_t ci = 0; ci < nch; ++ci) {
        int64_t k = childk[ci];
        uint64_t* kb1 = &kwbuf[nw];
        for (int64_t w = 0; w < nw; ++w)
          kb1[w] = nd_keyw[nodei * nw + w] ^ onehot[k * nw + w];
        Probe pr = table_find(ndtab.data(), (uint64_t)ntab - 1,
                              nd_keyw.data(), kb1);
        if (pr.idx >= 0) continue;
        if (nnode >= MAXNODES || nq >= MAXNODES) return V4_BAIL_NODES;
        int64_t ch = nnode;
        for (int64_t w = 0; w < nw; ++w) nd_keyw[ch * nw + w] = kb1[w];
        ndtab[pr.slot] = slot_word(pr.fp, ch);
        int64_t nDc = toggle_D(&nd_D[nodei * MAXN], nD0, hid_[k],
                               &nd_D[ch * MAXN], MAXN);
        if (nDc < 0 || nDc > MAXN) return V4_BAIL_N;
        nd_meta[ch * 3 + _N_ND] = nDc;
        nd_meta[ch * 3 + _N_RIDX] = rsl[k];
        nd_meta[ch * 3 + _N_SCAN] = 0;
        for (int64_t m = 0; m < 2; ++m) {
          int64_t cs = ctx0 + m;
          nd_hi[(ch * 2 + m) * 3 + 0] =
              cx_si[cs * _NCXSI + _S_XOK] ? _T_E : _T_C;
          nd_hi[(ch * 2 + m) * 3 + 1] = cs;
          nd_hi[(ch * 2 + m) * 3 + 2] = k;
          nd_hf[ch * 2 + m] = Uc_[m * H + k] - cx_sf[cs];
        }
        nnode += 1;
        cnt += 1;
        hp_f[nq * 2 + 0] = tU[k];
        hp_f[nq * 2 + 1] = tU[k];
        hp_i[nq * 4 + 0] = cnt;
        hp_i[nq * 4 + 1] = ch;
        hp_i[nq * 4 + 2] = depth + 1;
        hp_i[nq * 4 + 3] = 1;
        nq += 1;
      }
    }
    epilogue(nseen, &out_tstar, &out_R);
    out_nseen = nseen;
    out_rounds = rounds;
    out_nexact = nexact;
    return V4_OK;
  }

  // ---- staging helpers ----
  inline void stage(const uint8_t* det0, const double* w0,
                    const int64_t* md0, int64_t n0, const int64_t* md1,
                    int64_t n1, int mode) {
    epi_run_ = (mode < 0) ? epi_mode_ : mode;
    std::memcpy(det0_.data(), det0, (size_t)BND);
    w0_[0] = w0[0];
    w0_[1] = w0[1];
    nrmd0_ = n0;
    nrmd1_ = n1;
    if (n0 > SCRW || n1 > SCRW) return;   // body() bails on this
    std::memcpy(rmd0_.data(), md0, (size_t)n0 * 2 * sizeof(int64_t));
    std::memcpy(rmd1_.data(), md1, (size_t)n1 * 2 * sizeof(int64_t));
  }
};

}  // namespace
}  // namespace caliper_core

// ---------------------------------------------------------------------------
// pybind11 module
// ---------------------------------------------------------------------------
namespace {

using caliper_core::Engine;
using f64arr = py::array_t<double, py::array::c_style | py::array::forcecast>;
using i64arr = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;
using boolarr = py::array_t<bool, py::array::c_style | py::array::forcecast>;

// The two sort replicas, exposed so the Python side can check them against
// the numpy and numba it runs (the interpreted fallback calls np.argsort and
// numba's np.argsort; the shot must not depend on which path scored it).
py::array_t<int64_t> npy_argsort_py(f64arr v) {
  const int64_t n = v.shape(0);
  py::array_t<int64_t> out(n);
  int64_t* o = out.mutable_data();
  for (int64_t i = 0; i < n; ++i) o[i] = i;
  std::vector<int64_t> sl(256), sr(256), sd(256);
  caliper_core::npy_argsort(v.data(), o, n, sl.data(), sr.data(), sd.data());
  return out;
}

py::array_t<int64_t> nb_argsort_py(f64arr v) {
  const int64_t n = v.shape(0);
  if (n > 64) throw std::invalid_argument("nb_argsort: n > 64");
  py::array_t<int64_t> out(n);
  caliper_core::nb_argsort(v.data(), out.mutable_data(), n);
  return out;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
  m.doc() = "Caliper search and score (stages B and C), bitwise C++ port";

  py::class_<Engine>(m, "Engine")
      .def(py::init<f64arr, f64arr, f64arr, i64arr, i64arr, f64arr, int>(),
           py::arg("T"), py::arg("THid"), py::arg("THB"), py::arg("hid"),
           py::arg("cfg"), py::arg("cfgf"), py::arg("epi_mode") = 0)
      .def_readwrite("epi_mode", &Engine::epi_mode_)
      .def_readonly("H", &Engine::H)
      .def_readonly("BND", &Engine::BND)
      .def_readonly("obs", &Engine::obs)
      // One shot.  Returns (tstar, R, bail, rounds, nseen); bail != 0 means
      // nothing was emitted and the shot must be scored on the interpreted
      // path.  md0/md1 may be (k, 2) or flat (2k,).
      .def("run",
           [](Engine& e, boolarr det0, f64arr w0, i64arr md0, i64arr md1,
              int epi_mode) {
             if (det0.ndim() != 1 || det0.shape(0) != e.BND)
               throw std::invalid_argument("det0 length != BND");
             if (w0.size() != 2) throw std::invalid_argument("w0 size != 2");
             e.stage(reinterpret_cast<const uint8_t*>(det0.data()), w0.data(),
                     md0.data(), md0.size() / 2, md1.data(), md1.size() / 2,
                     epi_mode);
             int st = e.body();
             return py::make_tuple(e.out_tstar, e.out_R, st, e.out_rounds,
                                   e.out_nseen);
           },
           py::arg("det0"), py::arg("w0"), py::arg("md0"), py::arg("md1"),
           py::arg("epi_mode") = -1)
      // A batch.  rows (n, BND) bool, w0s (n, 2), md0/md1 the class-0 and
      // class-1 root pairings concatenated, mdlen (n, 2) their row counts.
      // Returns (tstar[n], R[n], bail[n]).  Runs without the GIL; one Engine
      // must not be used by two threads at once.
      .def("run_batch",
           [](Engine& e, boolarr rows, f64arr w0s, i64arr md0, i64arr md1,
              i64arr mdlen, int epi_mode) {
             if (rows.ndim() != 2 || rows.shape(1) != e.BND)
               throw std::invalid_argument("rows width != BND");
             const int64_t n = rows.shape(0);
             if (w0s.size() != 2 * n || mdlen.size() != 2 * n)
               throw std::invalid_argument("run_batch: length mismatch");
             const int64_t* ml = mdlen.data();
             int64_t t0 = 0, t1 = 0;
             for (int64_t i = 0; i < n; ++i) {
               if (ml[2 * i] < 0 || ml[2 * i + 1] < 0)
                 throw std::invalid_argument("run_batch: negative mdlen");
               t0 += ml[2 * i];
               t1 += ml[2 * i + 1];
             }
             if (md0.size() != 2 * t0 || md1.size() != 2 * t1)
               throw std::invalid_argument("run_batch: md / mdlen mismatch");
             py::array_t<double> ts(n), Rs(n);
             py::array_t<int64_t> bb(n);
             double* tsp = ts.mutable_data();
             double* Rsp = Rs.mutable_data();
             int64_t* bbp = bb.mutable_data();
             const bool* rp = rows.data();
             const double* wp = w0s.data();
             const int64_t* m0 = md0.data();
             const int64_t* m1 = md1.data();
             {
               py::gil_scoped_release rel;
               int64_t o0 = 0, o1 = 0;
               for (int64_t i = 0; i < n; ++i) {
                 const int64_t k0 = ml[i * 2 + 0];
                 const int64_t k1 = ml[i * 2 + 1];
                 e.stage(reinterpret_cast<const uint8_t*>(rp + i * e.BND),
                         wp + i * 2, m0 + o0 * 2, k0, m1 + o1 * 2, k1,
                         epi_mode);
                 o0 += k0;
                 o1 += k1;
                 const int st = e.body();
                 tsp[i] = e.out_tstar;
                 Rsp[i] = e.out_R;
                 bbp[i] = st;
               }
             }
             return py::make_tuple(ts, Rs, bb);
           },
           py::arg("rows"), py::arg("w0s"), py::arg("md0"), py::arg("md1"),
           py::arg("mdlen"), py::arg("epi_mode") = -1)
      // The table of the last shot run, in insertion order:
      // (key words (nseen, nw) uint64, w0, w1, exact0, exact1).
      .def("seen_table", [](Engine& e) {
        int64_t n = e.out_nseen;
        auto kw = py::array_t<uint64_t>({(py::ssize_t)n, (py::ssize_t)e.nw});
        auto w0 = py::array_t<double>(n);
        auto w1 = py::array_t<double>(n);
        auto e0 = py::array_t<bool>(n);
        auto e1 = py::array_t<bool>(n);
        uint64_t* kwp = kw.mutable_data();
        for (int64_t i = 0; i < n; ++i) {
          const int32_t ref = e.sref_[i];
          const uint64_t* base =
              (ref < 0) ? e.nd_keyw.data()
                        : &e.nd_keyw[e.scan_node_[ref >> 16] * e.nw];
          const uint64_t* oh =
              (ref < 0) ? nullptr : &e.onehot[(ref & 0xFFFF) * e.nw];
          for (int64_t w = 0; w < e.nw; ++w)
            kwp[i * e.nw + w] = base[w] ^ (oh ? oh[w] : (uint64_t)0);
        }
        for (int64_t i = 0; i < n; ++i) {
          *w0.mutable_data(i) = e.swp_[i * 2 + 0];
          *w1.mutable_data(i) = e.swp_[i * 2 + 1];
          *e0.mutable_data(i) = e.sep_[i * 2 + 0] != 0;
          *e1.mutable_data(i) = e.sep_[i * 2 + 1] != 0;
        }
        return py::make_tuple(kw, w0, w1, e0, e1);
      });

  m.def("npy_argsort", &npy_argsort_py, py::arg("v"));
  m.def("nb_argsort", &nb_argsort_py, py::arg("v"));
  m.attr("MAXN") = (int)caliper_core::MAXN;
  m.attr("MAXNM") = (int)caliper_core::MAXNM;
  m.attr("EPI_CHAIN") = (int)caliper_core::EPI_CHAIN;
  m.attr("EPI_LIBM") = (int)caliper_core::EPI_LIBM;
  m.attr("EPI_SIMD") = (int)caliper_core::EPI_SIMD;
}
