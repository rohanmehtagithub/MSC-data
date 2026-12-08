// caliper._prep -- Caliper stage A (the two decoder runs) and the closed gap.
//
// Reproduces, bit for bit, the production prep of the open-boundary score:
//
//   two-call prep_rows (methods/two_call.py, TwoCall.prep_rows)
//       -> (det0, w0, ShotTC(cstar, md, md_fallback, gap_keys))
//   caliper_shared_root_tc
//       -> md_other (the class-(1-c*) matched-dets array)
//
// with two of the four per-shot pymatching solves removed:
//
//   * production issues 4 solves/shot
//       free:  decode_to_edges_array          (edges)
//       free:  decode_to_matched_dets_array   (md_free)          [same row]
//       gap :  decode_batch                   (w_other)
//       gap :  decode_to_matched_dets_array   (md_other)         [same row]
//     each pair solves an identical syndrome and differs only in which
//     by-product of the finished blossom state the Python API hands back.
//   * pm::decode_detection_events_to_edges already populates
//     mwpm.flooder.match_edges on its way to the edge list, so ONE free solve
//     yields both `edges` and `md_free`.
//   * pm::decode_detection_events_to_match_edges yields md_other, and its
//     integer solution weight is the sum of the matched pairs' distances in
//     an integer distance table built once from the gap search graph (the
//     same integers Mwpm::extract_paths_from_match_edges sums).
//
// Everything else (edge classification, the most likely hidden completion,
// the discretised class-c* weight, the matched-dets surgery and its fallback
// certification) is a literal port of methods/two_call.py, preserving the
// container iteration orders that decide `md` row order and `_trace` outcomes.
// `certify=true` runs production's literal 4-solve sequence next to the fused
// one and cross-checks them (an error on any difference in md_free, a count
// of weight-route mismatches otherwise).
//
// The matching graphs arrive as edge lists serialised from the Python
// pymatching.Matching objects (graph_blob.h), replayed in their original
// order, so every decode here sees the graph the Python matcher sees.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "graph_blob.h"
#include "pymatching/sparse_blossom/driver/mwpm_decoding.h"
#include "pymatching/sparse_blossom/driver/user_graph.h"

namespace py = pybind11;

namespace caliper_prep {
namespace {

// methods/two_call.py::_int_w -- round-half-away-from-zero, then doubled.
// Deliberately spelled the way the Python does it (floor(x+0.5)) rather than
// as std::round, so the derived class-c* weight matches production even on the
// (never observed here) inputs where the two disagree.
inline int64_t int_w(double w, double C) {
    double x = w * C;
    if (x >= 0.0)
        return (int64_t)std::floor(x + 0.5) * 2;
    return -(int64_t)std::floor(-x + 0.5) * 2;
}

}  // namespace

class PrepEngine {
   public:
    static constexpr int64_t APSP_INF = INT64_MAX / 4;

    PrepEngine(
        const std::string &gap_blob,
        const std::string &free_blob,
        int64_t base,
        int64_t W_gap,
        int64_t W_free,
        int64_t obs_node,
        py::array_t<int64_t> hidden)
        : base_(base), W_gap_(W_gap), W_free_(W_free), obs_(obs_node) {
        gap_graph_ = load_graph(gap_blob);
        free_graph_ = load_graph(free_blob);

        auto h = hidden.unchecked<1>();
        hidden_.resize(h.shape(0));
        for (py::ssize_t i = 0; i < h.shape(0); i++)
            hidden_[i] = h(i);
        H_ = (int64_t)hidden_.size();
        if (W_free_ != W_gap_ + H_)
            throw std::invalid_argument("W_free != W_gap + len(hidden)");

        // Both matchers are used with their search graphs: the free one needs
        // it for decode_to_edges, the gap one for extract_paths_from_match_edges.
        // to_matching_graph() is invoked identically either way, so the blossom
        // solves are unaffected by the extra SearchFlooder.
        gap_mwpm_ = &gap_graph_->get_mwpm_with_search_graph();
        free_mwpm_ = &free_graph_->get_mwpm_with_search_graph();
        gap_nodes0_ = &gap_mwpm_->flooder.graph.nodes[0];
        free_nodes0_ = &free_mwpm_->flooder.graph.nodes[0];
        gap_norm_ = gap_mwpm_->flooder.graph.normalising_constant;

        // A SECOND copy of the gap graph, kept in production's exact
        // configuration -- `get_mwpm()`, i.e. NO SearchFlooder, which is what
        // `eng.gap_matcher` carries when only decode_batch /
        // decode_to_matched_dets_array are called on it.  closed_gap() runs on
        // this one so its latency is not charged for a search graph it never
        // uses.
        closed_graph_ = load_graph(gap_blob);
        closed_mwpm_ = &closed_graph_->get_mwpm();
        closed_norm_ = closed_mwpm_->flooder.graph.normalising_constant;
        closed_obs_scratch_.assign(
            std::max<size_t>(1, closed_mwpm_->flooder.graph.num_observables),
            0);
        gap_obs_scratch_.assign(
            std::max<size_t>(1, gap_mwpm_->flooder.graph.num_observables), 0);

        // gap-matcher integer weight table, keyed exactly like
        // two_call.TwoCall.gap_iw: (u, -1) for boundary edges, (min, max)
        // otherwise.  C = (2^24 - 1) / max |w|, same constant PyMatching uses.
        double wmax = 0.0, fmax = 0.0;
        for (auto &e : gap_graph_->edges)
            wmax = std::max(wmax, std::abs(e.weight));
        for (auto &e : free_graph_->edges)
            fmax = std::max(fmax, std::abs(e.weight));
        if (fmax != wmax)
            throw std::invalid_argument(
                "free/gap matcher max |w| differ; the two-call w0 derivation "
                "would not be bitwise");
        C_gap_ = (double)((1 << 24) - 1) / wmax;
        twoC_gap_ = C_gap_ * 2.0;
        iw_.assign((size_t)(W_gap_ + 1) * (size_t)(W_gap_ + 1), INT64_MIN);
        for (auto &e : gap_graph_->edges) {
            int64_t a, b;
            if (e.node2 == SIZE_MAX) {
                a = (int64_t)e.node1;
                b = -1;
            } else {
                a = (int64_t)std::min(e.node1, e.node2);
                b = (int64_t)std::max(e.node1, e.node2);
            }
            iw_[iw_idx(a, b)] = int_w(e.weight, C_gap_);
        }

        build_gap_apsp();

        // per-shot scratch, sized once
        parent_.assign(W_free_, -2);
        adj_head_.assign(W_free_ + 1, -1);
        assign_.assign(W_free_, INT64_MIN);
        stub_first_.assign(W_free_, -1);
        stub_count_.assign(W_free_, 0);
        comp_idx_.assign(W_free_, -1);
        det0_.assign(W_gap_, 0);
    }

    int64_t base() const { return base_; }
    int64_t W_gap() const { return W_gap_; }
    int64_t W_free() const { return W_free_; }
    double normalising_constant() const { return gap_norm_; }
    double C_gap() const { return C_gap_; }
    size_t gap_num_edges() const { return gap_graph_->edges.size(); }
    size_t free_num_edges() const { return free_graph_->edges.size(); }

    double closed_normalising_constant() const { return closed_norm_; }

    // -----------------------------------------------------------------------
    // CLOSED complementary gap
    // -----------------------------------------------------------------------
    /// The closed-boundary decode: both logical classes of the FULL detector
    /// record (hidden layer included), so nothing is derived and nothing is
    /// completed.  Production references, matched semantics for semantics:
    ///
    ///   PartialGapEngine.class_weights(det_vec)   -- decode_batch of
    ///     [det | obs=0 ; det | obs=1], returning w = [w_class0, w_class1];
    ///   PartialGapEngine.full_gap(det_vec)        -- (sort(w)[1] - sort(w)[0],
    ///     int(argmin(w))).
    ///
    /// For num_obs == 1, sort(w)[1] - sort(w)[0] and |w1 - w0| are the SAME
    /// double: with two elements the sort gives [min, max], and the absolute
    /// difference is the same subtraction with the operands swapped and
    /// negated -- IEEE negation is exact.
    ///
    /// full_rows: (n, base) uint8/bool -- the FULL record.  Unlike prep_rows
    /// the hidden columns are NOT zeroed.
    py::dict closed_gap(
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> full_rows) {
        if (full_rows.ndim() != 2)
            throw std::invalid_argument("full_rows must be 2-D");
        auto v = full_rows.unchecked<2>();
        const int64_t n = v.shape(0);
        if (v.shape(1) != base_)
            throw std::invalid_argument("full_rows must have `base` columns");

        py::array_t<double> w_out({(py::ssize_t)n, (py::ssize_t)2});
        py::array_t<double> gap_out((py::ssize_t)n);
        py::array_t<int64_t> cls_out((py::ssize_t)n);
        double *wp = w_out.mutable_data();
        double *gp = gap_out.mutable_data();
        int64_t *cp = cls_out.mutable_data();

        {
            py::gil_scoped_release nogil;
            for (int64_t s = 0; s < n; s++) {
                // class 0: the record as sampled, obs node silent
                build_dets(&v(s, 0), base_);
                const int64_t wi0 = closed_solve_weight();

                // class 1: the same record with the obs detector fired
                insert_obs(dets_);
                const int64_t wi1 = closed_solve_weight();
                n_closed_solves += 2;

                // Each class weight is rescaled on its own and only THEN
                // subtracted, exactly as decode_batch -> np.abs(w1 - w0) does.
                const double w0d = (double)wi0 / closed_norm_;
                const double w1d = (double)wi1 / closed_norm_;
                wp[2 * s] = w0d;
                wp[2 * s + 1] = w1d;
                // np.argmin breaks ties toward index 0
                cp[s] = (w0d <= w1d) ? 0 : 1;
                gp[s] = std::fabs(w1d - w0d);
            }
        }

        py::dict out;
        out["w"] = w_out;
        out["gap"] = gap_out;
        out["cls"] = cls_out;
        return out;
    }

    // Diagnostics filled by prep_rows.
    int64_t n_closed_solves = 0;
    int64_t n_md_fallback = 0;
    int64_t n_solves_free = 0;
    int64_t n_solves_gap = 0;
    int64_t n_weight_route_mismatch = 0;
    int64_t n_apsp_route_mismatch = 0;
    /// Shots where the Python `_surgery` would have raised KeyError instead of
    /// returning `ok=False` (a matched defect absent from the free correction's
    /// union-find, or a boundary pair with no terminal assigned).  We take the
    /// real-decode fallback, which is a strictly safer answer than a crash --
    /// but it IS a divergence from production's literal behaviour, so it is
    /// counted rather than swallowed.  0 on the 10k fixture.
    int64_t n_surgery_keyerror = 0;

    /// vis_rows: (n, base) uint8, hidden columns already zero OR not -- they
    /// are zeroed here, exactly as production prep_rows does.
    /// certify: false = fused (2 solves/shot, production semantics);
    ///          true  = production's literal 4-solve sequence next to the
    ///                  fused one, with every cross-check (slower).
    /// force_fallback: test hook, take the real-decode md fallback on every
    ///                 shot instead of the surgery.
    py::dict prep_rows(py::array_t<uint8_t, py::array::c_style | py::array::forcecast> vis_rows,
                       bool certify, bool force_fallback) {
        if (vis_rows.ndim() != 2)
            throw std::invalid_argument("vis_rows must be 2-D");
        auto v = vis_rows.unchecked<2>();
        const int64_t n = v.shape(0);
        if (v.shape(1) != base_)
            throw std::invalid_argument("vis_rows must have `base` columns");

        py::array_t<uint8_t> det0_out({(py::ssize_t)n, (py::ssize_t)W_gap_});
        py::array_t<double> w0_out({(py::ssize_t)n, (py::ssize_t)2});
        py::array_t<int64_t> cstar_out((py::ssize_t)n);
        py::array_t<uint8_t> fb_out((py::ssize_t)n);
        // root_md in CLASS order (class 0 first), which is what the search
        // core's batch entry point consumes: shot i's class-m pairing is the
        // next mdlen[i, m] rows of rmd{m}_flat.
        py::array_t<int64_t> mdlen({(py::ssize_t)n, (py::ssize_t)2});
        int64_t *mlp = mdlen.mutable_data();
        uint8_t *det0p = det0_out.mutable_data();
        double *w0p = w0_out.mutable_data();
        int64_t *cstarp = cstar_out.mutable_data();
        uint8_t *fbp = fb_out.mutable_data();

        std::vector<int64_t> rmd0_acc, rmd1_acc;
        rmd0_acc.reserve(n * 8);
        rmd1_acc.reserve(n * 8);

        std::memset(det0p, 0, (size_t)n * W_gap_);

        // Nothing in the shot loop touches a Python object, so the loop runs
        // without the GIL.
        {
        py::gil_scoped_release nogil;
        for (int64_t s = 0; s < n; s++) {
            uint8_t *det0 = det0p + (size_t)s * W_gap_;
            // vis = full_rows.copy(); vis[:, hidden] = False
            // (the input is uint8 0/1, so the copy is a memcpy)
            std::memcpy(det0, &v(s, 0), (size_t)base_);
            for (int64_t i = 0; i < H_; i++)
                det0[hidden_[i]] = 0;

            // ---- call 1: free matcher ----------------------------------
            build_dets(det0, base_);
            edges_.clear();
            pm::decode_detection_events_to_edges(*free_mwpm_, dets_, edges_);
            n_solves_free++;
            collect_match_edges(*free_mwpm_, free_nodes0_, md_free_);
            if (certify) {
                // production's second, redundant free solve
                pm::decode_detection_events_to_match_edges(*free_mwpm_, dets_);
                n_solves_free++;
                std::vector<int64_t> md2;
                collect_match_edges(*free_mwpm_, free_nodes0_, md2);
                if (md2 != md_free_)
                    throw std::runtime_error(
                        "free md differs between fused and split routes");
            }

            // ---- classify the free correction --------------------------
            flips_.clear();
            gk_.clear();
            bool drain = false;
            for (size_t e = 0; e < edges_.size(); e += 2) {
                int64_t a = edges_[e], b = edges_[e + 1];
                if (a > b) {
                    int64_t t = a;
                    a = b;
                    b = t;
                }
                if (b >= W_gap_) {
                    if (a != -1)
                        flips_.push_back(b - W_gap_);
                    continue;
                }
                if (a == -1 && b == obs_) {
                    drain = true;
                    continue;
                }
                gk_.push_back(a);
                gk_.push_back(b);
            }

            // det0[hidden[flips]] ^= True  (numpy fancy-index XOR toggles each
            // distinct position once; flips is duplicate-free by construction
            // because each hidden gadget edge occurs at most once)
            for (int64_t f : flips_)
                det0[hidden_[f]] ^= 1;

            int64_t cstar = drain ? 1 : 0;
            cstarp[s] = cstar;

            int64_t tot = 0;
            for (size_t k = 0; k < gk_.size(); k += 2) {
                int64_t a = gk_[k], b = gk_[k + 1];
                int64_t iw = (a == -1) ? iw_[iw_idx(b, -1)] : iw_[iw_idx(a, b)];
                if (iw == INT64_MIN)
                    throw std::runtime_error("free correction used an edge "
                                             "absent from the gap matcher");
                tot += iw;
            }
            w0p[2 * s + cstar] = (double)tot / twoC_gap_;

            // ---- md surgery --------------------------------------------
            bool ok = surgery(cstar);
            if (force_fallback)
                ok = false;  // test hook: exercise the real-decode fallback
            fbp[s] = ok ? 0 : 1;

            // ---- call 2: gap matcher, class 1 - c* ---------------------
            build_dets(det0, W_gap_);
            if (cstar == 0)
                insert_obs(dets_);  // other class == 1 -> obs node fires

            int64_t wint;
            if (certify) {
                std::fill(gap_obs_scratch_.begin(), gap_obs_scratch_.end(), 0);
                pm::total_weight_int wb = 0;
                pm::decode_detection_events(*gap_mwpm_, dets_,
                                            gap_obs_scratch_.data(), wb);
                n_solves_gap++;
                pm::decode_detection_events_to_match_edges(*gap_mwpm_, dets_);
                n_solves_gap++;
                collect_match_edges(*gap_mwpm_, gap_nodes0_, mdo_);
                wint = (int64_t)wb;
                if (weight_from_match_edges() != wint)
                    n_weight_route_mismatch++;
                if (weight_from_apsp(mdo_) != wint)
                    n_apsp_route_mismatch++;
            } else {
                pm::decode_detection_events_to_match_edges(*gap_mwpm_, dets_);
                n_solves_gap++;
                collect_match_edges(*gap_mwpm_, gap_nodes0_, mdo_);
                wint = weight_from_apsp(mdo_);
            }
            w0p[2 * s + (1 - cstar)] = (double)wint / gap_norm_;

            // ---- md fallback: real decode of the class-c* record -------
            if (!ok) {
                build_dets(det0, W_gap_);
                if (cstar == 1)
                    insert_obs(dets_);
                pm::decode_detection_events_to_match_edges(*gap_mwpm_, dets_);
                n_solves_gap++;
                collect_match_edges(*gap_mwpm_, gap_nodes0_, md_);
                n_md_fallback++;
            }

            // root_md in class order: (md, md_other) if cstar == 0 else
            // (md_other, md) -- methods.two_call.caliper_shared_root_tc.
            const std::vector<int64_t> &r0 = (cstar == 0) ? md_ : mdo_;
            const std::vector<int64_t> &r1 = (cstar == 0) ? mdo_ : md_;
            rmd0_acc.insert(rmd0_acc.end(), r0.begin(), r0.end());
            rmd1_acc.insert(rmd1_acc.end(), r1.begin(), r1.end());
            mlp[2 * s + 0] = (int64_t)(r0.size() / 2);
            mlp[2 * s + 1] = (int64_t)(r1.size() / 2);
        }
        }  // GIL reacquired

        py::dict out;
        out["det0"] = det0_out;
        out["w0"] = w0_out;
        out["cstar"] = cstar_out;
        out["md_fallback"] = fb_out;
        out["rmd0_flat"] = to_pairs(rmd0_acc);
        out["rmd1_flat"] = to_pairs(rmd1_acc);
        out["mdlen"] = mdlen;
        return out;
    }

   private:
    static py::array_t<int64_t> to_pairs(const std::vector<int64_t> &v) {
        py::array_t<int64_t> a({(py::ssize_t)(v.size() / 2), (py::ssize_t)2});
        if (!v.empty())
            std::memcpy(a.mutable_data(), v.data(), v.size() * sizeof(int64_t));
        return a;
    }

    /// dets_ = ascending indices j < len with row[j] != 0.
    ///
    /// The two detection-event lists are pure Caliper-only work (the closed
    /// gap builds its own from the raw record) and they were 0.48 us/shot of
    /// byte-at-a-time scanning over a 326-byte row holding ~4 non-zeros.
    /// Scanning 8 bytes at a time and bit-scanning only the non-zero words
    /// keeps the same ascending order, which pymatching requires and
    /// insert_obs asserts.
    inline void build_dets(const uint8_t *row, int64_t len) {
        dets_.clear();
        int64_t j = 0;
        for (; j + 8 <= len; j += 8) {
            uint64_t w;
            std::memcpy(&w, row + j, 8);
            while (w) {
                const int b = __builtin_ctzll(w) >> 3;
                dets_.push_back((uint64_t)(j + b));
                w &= ~((uint64_t)0xFF << (b << 3));
            }
        }
        for (; j < len; j++)
            if (row[j])
                dets_.push_back((uint64_t)j);
    }

    inline size_t iw_idx(int64_t a, int64_t b) const {
        return (size_t)(a + 1) * (size_t)(W_gap_ + 1) + (size_t)(b + 1);
    }

    // obs node fires: detection_events must stay ascending, and obs_ == base_
    // is above every real detector index, so a push_back is correct here.  The
    // assert keeps that assumption honest.
    inline void insert_obs(std::vector<uint64_t> &d) const {
        if (!d.empty() && d.back() >= (uint64_t)obs_)
            throw std::runtime_error("obs node is not the largest fired index");
        d.push_back((uint64_t)obs_);
    }

    static void collect_match_edges(pm::Mwpm &mwpm, const pm::DetectorNode *nodes0,
                                    std::vector<int64_t> &out) {
        out.clear();
        for (auto &e : mwpm.flooder.match_edges) {
            out.push_back(e.loc_from - nodes0);
            out.push_back(e.loc_to ? (int64_t)(e.loc_to - nodes0) : -1);
        }
    }

    // ---- integer APSP over the gap SEARCH graph -------------------------
    // `Mwpm::extract_paths_from_match_edges` costs one bidirectional Dijkstra
    // per matched pair (~7 us/shot here, a third of the whole stage) purely to
    // re-derive a number that is, by definition, the shortest-path distance
    // between the two matched detection events.  Tabulating those distances
    // once at construction turns the weight into |match_edges| array lookups.
    //
    // The table is built from `mwpm.search_flooder.graph`, i.e. from the very
    // `neighbor_weights` that extract_paths sums, so the arithmetic is the same
    // integers.  Two details of pm::SearchFlooder::run_until_collision are
    // reproduced exactly:
    //   * with a detector-node target, boundary edges are skipped
    //     (`neighbors[0] == nullptr` is stepped over unless target_type ==
    //     BOUNDARY), so paths may NOT route through the boundary;
    //   * with a boundary target the search stops at the first boundary edge
    //     reached, i.e. d(u, bnd) = min_v [ d(u, v) + w_bnd(v) ].
    void build_gap_apsp() {
        auto &g = gap_mwpm_->search_flooder.graph;
        Nd_ = (int64_t)g.nodes.size();
        const int64_t B = Nd_;  // boundary supernode index
        const int64_t M = Nd_ + 1;
        apsp_.assign((size_t)M * (size_t)M, APSP_INF);

        std::vector<int64_t> dist(Nd_);
        std::vector<uint8_t> done(Nd_);
        // simple binary heap over (dist, node)
        std::vector<std::pair<int64_t, int64_t>> heap;
        for (int64_t s = 0; s < Nd_; s++) {
            std::fill(dist.begin(), dist.end(), APSP_INF);
            std::fill(done.begin(), done.end(), 0);
            dist[s] = 0;
            heap.clear();
            heap.push_back({0, s});
            std::make_heap(heap.begin(), heap.end(), Cmp{});
            while (!heap.empty()) {
                std::pop_heap(heap.begin(), heap.end(), Cmp{});
                auto [d, u] = heap.back();
                heap.pop_back();
                if (done[u])
                    continue;
                done[u] = 1;
                auto &nd = g.nodes[u];
                for (size_t i = 0; i < nd.neighbors.size(); i++) {
                    if (!nd.neighbors[i])
                        continue;  // boundary edge: not traversable
                    int64_t v = nd.neighbors[i] - &g.nodes[0];
                    int64_t nw = d + (int64_t)nd.neighbor_weights[i];
                    if (nw < dist[v]) {
                        dist[v] = nw;
                        heap.push_back({nw, v});
                        std::push_heap(heap.begin(), heap.end(), Cmp{});
                    }
                }
            }
            int64_t best_b = APSP_INF;
            for (int64_t v = 0; v < Nd_; v++) {
                apsp_[(size_t)s * M + v] = dist[v];
                auto &nv = g.nodes[v];
                if (dist[v] != APSP_INF && !nv.neighbors.empty() &&
                    !nv.neighbors[0])
                    best_b = std::min(best_b,
                                      dist[v] + (int64_t)nv.neighbor_weights[0]);
            }
            apsp_[(size_t)s * M + B] = best_b;
            apsp_[(size_t)B * M + s] = best_b;
        }
        apsp_[(size_t)B * M + B] = 0;
    }

    struct Cmp {
        bool operator()(const std::pair<int64_t, int64_t> &a,
                        const std::pair<int64_t, int64_t> &b) const {
            return a.first > b.first;  // min-heap
        }
    };

    inline int64_t apsp(int64_t u, int64_t v) const {
        const int64_t M = Nd_ + 1;
        int64_t vv = (v < 0) ? Nd_ : v;
        int64_t d = apsp_[(size_t)u * M + vv];
        if (d == APSP_INF)
            throw std::runtime_error("matched pair has no path in the gap "
                                     "search graph");
        return d;
    }

    /// Solution weight as the sum of matched-pair distances (mdo_ / md_ rows).
    int64_t weight_from_apsp(const std::vector<int64_t> &md) const {
        int64_t w = 0;
        for (size_t i = 0; i < md.size(); i += 2)
            w += apsp(md[i], md[i + 1]);
        return w;
    }

    /// One closed-gap class solve on dets_: the integer solution weight, via
    /// the same pm::decode_detection_events that decode_batch calls.
    int64_t closed_solve_weight() {
        std::fill(closed_obs_scratch_.begin(), closed_obs_scratch_.end(), 0);
        pm::total_weight_int w = 0;
        pm::decode_detection_events(*closed_mwpm_, dets_,
                                    closed_obs_scratch_.data(), w);
        return (int64_t)w;
    }

    /// PyMatching's own >64-observable weight path: walk the shortest path
    /// behind each compressed match edge and sum the discretised edge weights.
    int64_t weight_from_match_edges() {
        std::fill(gap_obs_scratch_.begin(), gap_obs_scratch_.end(), 0);
        pm::total_weight_int w = 0;
        gap_mwpm_->extract_paths_from_match_edges(
            gap_mwpm_->flooder.match_edges, gap_obs_scratch_.data(), w);
        return (int64_t)w;
    }

    // ---- literal port of two_call.TwoCall._surgery / _trace --------------
    // Result lands in md_; returns the `ok` flag.  Container iteration orders
    // (edge-row order for adj, md-row order for bnd_defs, first-occurrence
    // order for the component map) are the ones the Python dicts give, because
    // they decide which boundary pair consumes which trail in _trace.
    bool surgery(int64_t cstar) {
        md_.clear();
        const size_t ne = edges_.size() / 2;

        for (int64_t x : touched_parent_)
            parent_[x] = -2;
        touched_parent_.clear();
        for (int64_t x : touched_adj_)
            adj_head_[x + 1] = -1;
        touched_adj_.clear();
        adj_next_.clear();
        adj_to_.clear();
        adj_ei_.clear();
        used_.assign(ne, 0);
        stubs_.clear();

        auto add_adj = [&](int64_t node, int64_t other, int64_t ei) {
            if (adj_head_[node + 1] == -1)
                touched_adj_.push_back(node);
            adj_to_.push_back(other);
            adj_ei_.push_back(ei);
            adj_next_.push_back(adj_head_[node + 1]);
            adj_head_[node + 1] = (int64_t)adj_to_.size() - 1;
        };
        auto touch_parent = [&](int64_t x) {
            if (parent_[x] == -2) {
                parent_[x] = x;
                touched_parent_.push_back(x);
            }
        };

        for (size_t e = 0; e < ne; e++) {
            int64_t a = edges_[2 * e], b = edges_[2 * e + 1];
            add_adj(a, b, (int64_t)e);
            if (b != a)
                add_adj(b, a, (int64_t)e);
            if (a != -1)
                touch_parent(a);
            if (b != -1)
                touch_parent(b);
            if (a == -1 || b == -1) {
                stubs_.push_back(a != -1 ? a : b);
            } else {
                int64_t ra = find(a), rb = find(b);
                if (ra != rb)
                    parent_[ra] = rb;
            }
        }
        // adjacency lists were built head-first; reverse them so iteration is
        // in edge-row order, matching Python's list.append order.
        reverse_adj();

        for (int64_t x : touched_stub_)
            stub_count_[x] = 0;
        touched_stub_.clear();
        for (int64_t s : stubs_) {
            int64_t c = find(s);
            if (stub_count_[c] == 0) {
                stub_first_[c] = s;
                touched_stub_.push_back(c);
            }
            stub_count_[c]++;
        }

        // bnd_defs, in md_free row order
        bnd_defs_.clear();
        for (size_t i = 0; i < md_free_.size(); i += 2) {
            int64_t u = md_free_[i], vv = md_free_[i + 1];
            if (u == -1 || vv == -1)
                bnd_defs_.push_back(vv == -1 ? u : vv);
        }
        for (int64_t x : touched_comp_)
            comp_idx_[x] = -1;
        touched_comp_.clear();
        comp_roots_.clear();
        for (int64_t u : bnd_defs_) {
            if (u < 0 || u >= W_free_ || parent_[u] == -2) {
                n_surgery_keyerror++;  // Python: KeyError in find(u)
                return false;
            }
            int64_t c = find(u);
            if (comp_idx_[c] == -1) {
                comp_idx_[c] = (int64_t)comp_roots_.size();
                touched_comp_.push_back(c);
                comp_roots_.push_back(c);
                if (comp_members_.size() < comp_roots_.size())
                    comp_members_.emplace_back();  // pooled, never shrunk
                comp_members_[comp_roots_.size() - 1].clear();
            }
            comp_members_[comp_idx_[c]].push_back(u);
        }

        for (int64_t x : touched_assign_)
            assign_[x] = INT64_MIN;
        touched_assign_.clear();
        for (size_t ci = 0; ci < comp_roots_.size(); ci++) {
            int64_t c = comp_roots_[ci];
            auto &us = comp_members_[ci];
            int64_t nss = stub_count_[c];
            if (us.size() == 1 && nss == 1) {
                set_assign(us[0], terminal_of(stub_first_[c]));
            } else {
                for (int64_t u : us) {
                    int64_t term;
                    if (!trace(u, term))
                        return false;
                    set_assign(u, term);
                }
            }
        }

        for (size_t i = 0; i < md_free_.size(); i += 2) {
            int64_t u = md_free_[i], vv = md_free_[i + 1];
            if (vv != -1 && u != -1) {
                md_.push_back(u);
                md_.push_back(vv);
                continue;
            }
            if (u == -1) {
                u = vv;
                vv = -1;
            }
            if (u == obs_ && cstar != 1)
                return false;
            int64_t t = assign_[u];
            if (t == INT64_MIN) {
                n_surgery_keyerror++;  // Python: KeyError in assign[u]
                return false;
            }
            if (t == obs_ && cstar != 1)
                return false;
            md_.push_back(u);
            md_.push_back(t);
        }
        return true;
    }

    inline void set_assign(int64_t u, int64_t t) {
        if (assign_[u] == INT64_MIN)
            touched_assign_.push_back(u);
        assign_[u] = t;
    }

    inline int64_t terminal_of(int64_t node) const {
        if (node >= W_gap_)
            return hidden_[node - W_gap_];
        if (node == obs_)
            return obs_;
        return -1;
    }

    int64_t find(int64_t x) {
        while (parent_[x] != x) {
            parent_[x] = parent_[parent_[x]];
            x = parent_[x];
        }
        return x;
    }

    void reverse_adj() {
        for (int64_t node : touched_adj_) {
            int64_t prev = -1, cur = adj_head_[node + 1];
            while (cur != -1) {
                int64_t nxt = adj_next_[cur];
                adj_next_[cur] = prev;
                prev = cur;
                cur = nxt;
            }
            adj_head_[node + 1] = prev;
        }
    }

    /// two_call.TwoCall._trace: follow the unique unused trail from defect u.
    bool trace(int64_t u, int64_t &term) {
        int64_t cur = u;
        bool have_prev = false;
        for (int iter = 0; iter < 1000000; iter++) {
            int64_t found = -1, cnt = 0;
            for (int64_t k = adj_head_[cur + 1]; k != -1; k = adj_next_[k]) {
                if (!used_[adj_ei_[k]]) {
                    if (cnt == 0)
                        found = k;
                    cnt++;
                    if (cnt > 1)
                        break;
                }
            }
            if (cnt != 1) {
                term = -2;
                return false;
            }
            used_[adj_ei_[found]] = 1;
            int64_t o = adj_to_[found];
            if (o == -1) {
                if (cur >= W_gap_) {
                    term = hidden_[cur - W_gap_];
                    return true;
                }
                if (cur == obs_ && have_prev) {
                    term = obs_;
                    return true;
                }
                term = -1;
                return true;
            }
            have_prev = true;
            cur = o;
        }
        term = -2;
        return false;
    }

    // ---- state ----------------------------------------------------------
    std::unique_ptr<pm::UserGraph> gap_graph_, free_graph_, closed_graph_;
    pm::Mwpm *gap_mwpm_ = nullptr, *free_mwpm_ = nullptr;
    pm::Mwpm *closed_mwpm_ = nullptr;
    double closed_norm_ = 0.0;
    std::vector<uint8_t> closed_obs_scratch_;
    const pm::DetectorNode *gap_nodes0_ = nullptr, *free_nodes0_ = nullptr;
    double gap_norm_ = 0.0, C_gap_ = 0.0, twoC_gap_ = 0.0;
    int64_t base_, W_gap_, W_free_, obs_, H_ = 0;
    std::vector<int64_t> hidden_;
    std::vector<int64_t> iw_;
    std::vector<int64_t> apsp_;
    int64_t Nd_ = 0;
    std::vector<uint8_t> gap_obs_scratch_;

    std::vector<uint64_t> dets_;
    std::vector<int64_t> edges_, md_free_, md_, mdo_, gk_, flips_;
    std::vector<uint8_t> det0_;

    std::vector<int64_t> parent_, touched_parent_;
    std::vector<int64_t> adj_head_, adj_next_, adj_to_, adj_ei_, touched_adj_;
    std::vector<uint8_t> used_;
    std::vector<int64_t> stubs_, stub_first_, stub_count_, touched_stub_;
    std::vector<int64_t> bnd_defs_, comp_idx_, comp_roots_, touched_comp_;
    std::vector<std::vector<int64_t>> comp_members_;
    std::vector<int64_t> assign_, touched_assign_;
};

}  // namespace caliper_prep

PYBIND11_MODULE(_prep, m) {
    using caliper_prep::PrepEngine;
    m.doc() = "Caliper stage A (two decoder runs per shot) and the closed gap "
              "(vendored, modified PyMatching 2.2.1)";
    py::class_<PrepEngine>(m, "PrepEngine")
        .def(py::init<const std::string &, const std::string &, int64_t,
                      int64_t, int64_t, int64_t, py::array_t<int64_t>>(),
             py::arg("gap_graph"), py::arg("free_graph"), py::arg("base"),
             py::arg("W_gap"), py::arg("W_free"), py::arg("obs_node"),
             py::arg("hidden"))
        .def("prep_rows", &PrepEngine::prep_rows, py::arg("vis_rows"),
             py::arg("certify") = false, py::arg("force_fallback") = false)
        .def("closed_gap", &PrepEngine::closed_gap, py::arg("full_rows"))
        .def_property_readonly("base", &PrepEngine::base)
        .def_property_readonly("W_gap", &PrepEngine::W_gap)
        .def_property_readonly("W_free", &PrepEngine::W_free)
        .def_property_readonly("normalising_constant",
                               &PrepEngine::normalising_constant)
        .def_property_readonly("closed_normalising_constant",
                               &PrepEngine::closed_normalising_constant)
        .def_property_readonly("C_gap", &PrepEngine::C_gap)
        .def_property_readonly("gap_num_edges", &PrepEngine::gap_num_edges)
        .def_property_readonly("free_num_edges", &PrepEngine::free_num_edges)
        .def_readonly("n_closed_solves", &PrepEngine::n_closed_solves)
        .def_readonly("n_md_fallback", &PrepEngine::n_md_fallback)
        .def_readonly("n_solves_free", &PrepEngine::n_solves_free)
        .def_readonly("n_solves_gap", &PrepEngine::n_solves_gap)
        .def_readonly("n_weight_route_mismatch",
                      &PrepEngine::n_weight_route_mismatch)
        .def_readonly("n_apsp_route_mismatch",
                      &PrepEngine::n_apsp_route_mismatch)
        .def_readonly("n_surgery_keyerror",
                      &PrepEngine::n_surgery_keyerror);
}
