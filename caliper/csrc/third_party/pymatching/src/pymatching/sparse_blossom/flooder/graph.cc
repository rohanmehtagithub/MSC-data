// Copyright 2022 PyMatching Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "pymatching/sparse_blossom/flooder/graph.h"

#include <algorithm>

// CALIPER CHANGE: nodes of degree above this keep the upstream full
// neighbour scan (the occupancy mask is 64 bits).
static constexpr size_t PREP_OCC_MAXDEG = 64;

#include "pymatching/sparse_blossom/flooder/graph_fill_region.h"
#include "pymatching/sparse_blossom/flooder_matcher_interop/mwpm_event.h"

namespace pm {

void MatchingGraph::add_edge(size_t u, size_t v, signed_weight_int weight, const std::vector<size_t>& observables) {
    size_t larger_node = std::max(u, v);
    if (larger_node + 1 > nodes.size()) {
        throw std::invalid_argument(
            "Node " + std::to_string(larger_node) +
            " exceeds number of nodes "
            "in graph (" +
            std::to_string(num_nodes) + ")");
    }

    if (weight < 0) {
        update_negative_weight_observables(observables);
        update_negative_weight_detection_events(u);
        update_negative_weight_detection_events(v);
        negative_weight_sum += weight;
    }

    // We don't actually add self-loops into the graph (since a self loop with positive weight should never be added
    // to the solution, since it causes no detection events). However, if it has a negative edge weight, then it is
    // always included, and is handled by the negative weight case above.
    if (u == v)
        return;

    pm::obs_int obs_mask = 0;
    if (num_observables <= sizeof(pm::obs_int) * 8) {
        for (auto obs : observables)
            obs_mask ^= (pm::obs_int)1 << obs;
    }

    nodes[u].neighbors.push_back(&(nodes[v]));
    nodes[u].neighbor_weights.push_back(std::abs(weight));
    nodes[u].neighbor_observables.push_back(obs_mask);

    nodes[v].neighbors.push_back(&(nodes[u]));
    nodes[v].neighbor_weights.push_back(std::abs(weight));
    nodes[v].neighbor_observables.push_back(obs_mask);
}

void MatchingGraph::add_boundary_edge(size_t u, signed_weight_int weight, const std::vector<size_t>& observables) {
    if (u >= nodes.size()) {
        throw std::invalid_argument(
            "Node " + std::to_string(u) +
            " exceeds number of nodes "
            "in graph (" +
            std::to_string(num_nodes) + ")");
    }

    pm::obs_int obs_mask = 0;
    if (num_observables <= sizeof(pm::obs_int) * 8) {
        for (auto obs : observables)
            obs_mask ^= (pm::obs_int)1 << obs;
    }

    if (weight < 0) {
        update_negative_weight_observables(observables);
        update_negative_weight_detection_events(u);
        negative_weight_sum += weight;
    }

    auto& n = nodes[u];
    if (!n.neighbors.empty() && n.neighbors[0] == nullptr) {
        throw std::invalid_argument("Max one boundary edge.");
    }
    n.neighbors.insert(n.neighbors.begin(), 1, nullptr);
    n.neighbor_weights.insert(n.neighbor_weights.begin(), 1, std::abs(weight));
    n.neighbor_observables.insert(n.neighbor_observables.begin(), 1, obs_mask);
}

MatchingGraph::MatchingGraph(size_t num_nodes, size_t num_observables)
    : negative_weight_sum(0), num_nodes(num_nodes), num_observables(num_observables), normalising_constant(0) {
    nodes.resize(num_nodes);
}

MatchingGraph::MatchingGraph(size_t num_nodes, size_t num_observables, double normalising_constant)
    : negative_weight_sum(0),
      num_nodes(num_nodes),
      num_observables(num_observables),
      normalising_constant(normalising_constant) {
    nodes.resize(num_nodes);
}

MatchingGraph::MatchingGraph(MatchingGraph&& graph) noexcept
    : nodes(std::move(graph.nodes)),
      negative_weight_detection_events_set(std::move(graph.negative_weight_detection_events_set)),
      negative_weight_observables_set(std::move(graph.negative_weight_observables_set)),
      negative_weight_sum(graph.negative_weight_sum),
      is_user_graph_boundary_node(std::move(graph.is_user_graph_boundary_node)),
      num_nodes(graph.num_nodes),
      num_observables(graph.num_observables),
      normalising_constant(graph.normalising_constant) {
}

MatchingGraph::MatchingGraph() : negative_weight_sum(0), num_nodes(0), num_observables(0), normalising_constant(0) {
}

void MatchingGraph::build_scan_tables() {
    // Two capabilities, deliberately separate:
    //
    //   scan_tables_ok  -- this node may use the mask-driven scan.  Needs its
    //                      own ranking, degree <= PREP_OCC_MAXDEG, AND every
    //                      neighbour able to publish into it.
    //   nbr_rev_rank    -- this node can publish its own occupancy changes
    //                      into its neighbours' masks.  Needed even when the
    //                      node itself takes the full scan, because its
    //                      neighbours may not: publish_occupancy indexes this
    //                      table on EVERY occupancy change.  (Leaving it
    //                      empty for full-scan nodes was an out-of-bounds
    //                      read; unreachable on graphs of degree <= 64, but
    //                      it segfaulted when PREP_OCC_MAXDEG was lowered
    //                      to force the mixed case.)
    const size_t N = nodes.size();
    std::vector<std::vector<uint8_t>> slot_rank(N);

    // Pass 1: each node's (weight, slot) ranking of its non-boundary slots.
    for (size_t u = 0; u < N; u++) {
        auto& n = nodes[u];
        const size_t d = n.neighbors.size();
        n.occupied_rank_mask = 0;
        n.rank_valid_mask = 0;
        n.scan_start = (d != 0 && n.neighbors[0] == nullptr) ? 1 : 0;
        n.scan_tables_ok = false;
        n.nbr_wsort.clear();
        n.nbr_rev_rank.assign(d, 0);
        if (d == 0 || d > PREP_OCC_MAXDEG)
            continue;   // keeps the full scan; still publishes (pass 2)
        for (size_t i = n.scan_start; i < d; i++)
            n.nbr_wsort.push_back((uint8_t)i);
        std::stable_sort(n.nbr_wsort.begin(), n.nbr_wsort.end(),
                         [&n](uint8_t a, uint8_t b) {
                             return n.neighbor_weights[a] < n.neighbor_weights[b];
                         });
        slot_rank[u].assign(d, 0);
        for (uint8_t r = 0; r < (uint8_t)n.nbr_wsort.size(); r++)
            slot_rank[u][n.nbr_wsort[r]] = r;
        n.rank_valid_mask = n.nbr_wsort.size() == 64
                                ? ~(uint64_t)0
                                : (((uint64_t)1 << n.nbr_wsort.size()) - 1);
        n.scan_tables_ok = true;
    }

    // Pass 2: the rank this node occupies on the far side of each slot.  A
    // node that cannot be indexed unambiguously (a parallel edge would do it)
    // cannot publish, so every neighbour of it loses the fast scan.
    std::vector<uint8_t> banned(N, 0);
    for (size_t u = 0; u < N; u++) {
        auto& n = nodes[u];
        const size_t d = n.neighbors.size();
        for (size_t i = 0; i < d; i++) {
            DetectorNode* y = n.neighbors[i];
            if (y == nullptr)
                continue;   // boundary slot; entry unused
            size_t found = SIZE_MAX, hits = 0;
            for (size_t j = 0; j < y->neighbors.size(); j++)
                if (y->neighbors[j] == &n) {
                    found = j;
                    hits++;
                }
            const size_t yi = (size_t)(y - &nodes[0]);
            if (hits != 1 || !y->scan_tables_ok || found >= slot_rank[yi].size()) {
                if (hits != 1)
                    banned[yi] = 1;   // y's mask can never be kept exact
                continue;
            }
            n.nbr_rev_rank[i] = slot_rank[yi][found];
        }
    }

    // Pass 3: nodes whose mask cannot be kept exact take the full scan.
    for (size_t u = 0; u < N; u++) {
        if (!banned[u])
            continue;
        auto& n = nodes[u];
        n.scan_tables_ok = false;
        n.nbr_wsort.clear();
        n.rank_valid_mask = 0;
        n.occupied_rank_mask = 0;
    }
}

void MatchingGraph::update_negative_weight_observables(const std::vector<size_t>& observables) {
    for (auto& obs : observables) {
        auto it = negative_weight_observables_set.find(obs);
        if (it == negative_weight_observables_set.end()) {
            negative_weight_observables_set.insert(obs);
        } else {
            negative_weight_observables_set.erase(it);
        }
    }
}

void MatchingGraph::update_negative_weight_detection_events(size_t node_id) {
    auto it = negative_weight_detection_events_set.find(node_id);
    if (it == negative_weight_detection_events_set.end()) {
        negative_weight_detection_events_set.insert(node_id);
    } else {
        negative_weight_detection_events_set.erase(it);
    }
}

}  // namespace pm
