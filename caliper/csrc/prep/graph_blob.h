// Loader for a matching graph serialised by caliper/_graphs.py (graph_blob).
//
// Format "CPPREPG1", all little-endian:
//   magic[8], num_nodes u64, num_observables u64,
//   num_boundary u64, boundary node ids u64[num_boundary],
//   num_edges u64, then per edge:
//     node1 i64, node2 i64 (-1 = boundary edge), weight f64,
//     error_probability f64, num_fault_ids u64, fault ids u64[...]
// The edges are those of pymatching.Matching.edges(), in that order.
// Replaying them in their original order rebuilds the same graph: edge order
// decides per-node neighbour order, hence the MatchingGraph adjacency order,
// hence the blossom's tie-breaks and the order of its match edges.
#ifndef CALIPER_PREP_GRAPH_BLOB_H
#define CALIPER_PREP_GRAPH_BLOB_H

#include <cstdint>
#include <cstring>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "pymatching/sparse_blossom/driver/user_graph.h"

namespace caliper_prep {

struct Reader {
    const uint8_t *p, *end;
    template <typename T>
    T get() {
        if (p + sizeof(T) > end)
            throw std::runtime_error("graph blob truncated");
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
};

// Replays the serialized UserEdge list in its original order, which is what
// makes the rebuilt graph identical (edge order -> per-node neighbour order ->
// MatchingGraph adjacency order -> blossom tie-breaks and match_edges order).
inline std::unique_ptr<pm::UserGraph> load_graph(const std::string &blob) {
    const uint8_t *bp = reinterpret_cast<const uint8_t *>(blob.data());
    Reader r{bp, bp + blob.size()};
    if (blob.size() < 8 || std::memcmp(r.p, "CPPREPG1", 8) != 0)
        throw std::runtime_error("graph blob: bad magic");
    r.p += 8;

    uint64_t num_nodes = r.get<uint64_t>();
    uint64_t num_obs = r.get<uint64_t>();
    uint64_t num_bnd = r.get<uint64_t>();
    std::set<size_t> bnd;
    for (uint64_t i = 0; i < num_bnd; i++)
        bnd.insert((size_t)r.get<uint64_t>());
    uint64_t num_edges = r.get<uint64_t>();

    // Heap-allocated and never moved: UserNode::neighbors holds
    // std::list<UserEdge>::iterators and UserGraph caches an Mwpm whose
    // DetectorNode addresses we keep, so the object must stay pinned.
    auto gp = std::make_unique<pm::UserGraph>(num_nodes, num_obs);
    pm::UserGraph &g = *gp;
    std::vector<size_t> fids;
    for (uint64_t i = 0; i < num_edges; i++) {
        int64_t n1 = r.get<int64_t>();
        int64_t n2 = r.get<int64_t>();
        double w = r.get<double>();
        double p = r.get<double>();
        uint64_t nf = r.get<uint64_t>();
        if (n1 < 0 || (uint64_t)n1 >= num_nodes || n2 < -1 ||
            (n2 >= 0 && (uint64_t)n2 >= num_nodes))
            throw std::runtime_error("graph blob: node id out of range");
        fids.clear();
        for (uint64_t k = 0; k < nf; k++)
            fids.push_back((size_t)r.get<uint64_t>());
        // DISALLOW: the dumped list is already merged, so no parallel edges can
        // appear; if one did we want a hard error rather than a silent merge.
        if (n2 < 0)
            g.add_or_merge_boundary_edge(n1, fids, w, p, pm::DISALLOW);
        else
            g.add_or_merge_edge(n1, n2, fids, w, p, pm::DISALLOW);
    }
    if (!bnd.empty())
        g.set_boundary(bnd);
    g.set_min_num_observables(num_obs);
    if (r.p != r.end)
        throw std::runtime_error("graph blob: trailing bytes");
    return gp;
}

}  // namespace caliper_prep

#endif  // CALIPER_PREP_GRAPH_BLOB_H
