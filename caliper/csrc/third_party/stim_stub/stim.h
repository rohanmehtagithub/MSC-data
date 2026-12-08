// Minimal `stim.h` stand-in for the vendored PyMatching v2.2.1 sources.
//
// WHY THIS EXISTS
// ---------------
// PyMatching's sparse-blossom core is completely independent of Stim.  Stim is
// pulled in only by three *entry points* that parse a
// `stim::DetectorErrorModel` into a matching graph:
//
//   pm::detector_error_model_to_weighted_graph   (driver/io.cc)
//   pm::detector_error_model_to_matching_graph   (driver/io.cc)
//   pm::detector_error_model_to_mwpm             (driver/mwpm_decoding.cc)
//   pm::detector_error_model_to_user_graph       (driver/user_graph.cc)
//
// Caliper never uses those: the two matching graphs are built by the Python
// pymatching package, serialised as explicit edge lists (caliper/_graphs.py,
// graph_blob) and rebuilt here through pm::UserGraph::add_or_merge_*.
// Linking all of libstim just so four never-called functions resolve would add
// minutes to every build and tens of MB to the artifact.
//
// This header therefore declares exactly the Stim surface those four functions
// touch -- `count_detectors`, `count_observables`,
// `iter_flatten_error_instructions`, and the `DemInstruction` /`DemTarget`
// fields read inside `pm::iter_detector_error_model_edges` -- with a DEM type
// that is always empty.  The four functions compile and would return empty
// graphs; calling them is a programming error and is impossible from the
// Caliper bindings, which do not expose them.  Nothing in this file is on any
// code path that Caliper executes.

#ifndef CALIPER_PLUS_STIM_STUB_H
#define CALIPER_PLUS_STIM_STUB_H

// Upstream PyMatching leans on stim.h to transitively pull in parts of the
// standard library (e.g. mwpm_decoding.cc uses assert()); include those here
// so the vendored sources stay unmodified.
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace stim {

struct DemTarget {
    uint64_t data = 0;
    bool is_relative_detector_id() const {
        return false;
    }
    bool is_observable_id() const {
        return false;
    }
    bool is_separator() const {
        return false;
    }
    uint64_t val() const {
        return 0;
    }
};

struct DemInstruction {
    std::vector<double> arg_data;
    std::vector<DemTarget> target_data;
};

struct DetectorErrorModel {
    size_t count_detectors() const {
        return 0;
    }
    size_t count_observables() const {
        return 0;
    }
    template <typename Callback>
    void iter_flatten_error_instructions(const Callback &) const {}
};

}  // namespace stim

#endif  // CALIPER_PLUS_STIM_STUB_H
