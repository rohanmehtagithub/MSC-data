"""Build the two C++ extensions.

caliper._core  stages B and C (the search and the score), a bitwise port of
               the production numba kernel.
caliper._prep  stage A (two decoder runs per shot) and the closed gap, on a
               vendored, modified PyMatching 2.2.1 (see NOTICE).

Both are compiled with strict IEEE semantics (-ffp-contract=off, no
fast-math): the results are pinned bit for bit to the production code.  The
compiler is whatever setuptools picks for this Python (override with CC and
CXX).
"""
import os
import sys

from pybind11.setup_helpers import ParallelCompile, Pybind11Extension
from setuptools import setup

ParallelCompile("CALIPER_BUILD_JOBS", default=0).install()

STRICT_FP = ["-ffp-contract=off", "-fno-fast-math"]
if sys.platform == "win32":
    STRICT_FP = ["/fp:strict"]

PM = "csrc/third_party/pymatching/src"
PM_SOURCES = [
    f"{PM}/pymatching/sparse_blossom/{m}.cc" for m in (
        "driver/io",
        "driver/mwpm_decoding",
        "driver/user_graph",
        "flooder/graph",
        "flooder/detector_node",
        "flooder/graph_fill_region",
        "flooder/match",
        "flooder/graph_flooder",
        "flooder_matcher_interop/compressed_edge",
        "flooder_matcher_interop/region_edge",
        "flooder_matcher_interop/mwpm_event",
        "matcher/alternating_tree",
        "matcher/mwpm",
        "tracker/flood_check_event",
        "search/search_graph",
        "search/search_detector_node",
        "search/search_flooder",
    )
] + [f"{PM}/pymatching/rand/rand_gen.cc"]

unix = sys.platform != "win32"
core = Pybind11Extension(
    "caliper._core",
    ["csrc/core/caliper_core.cpp"],
    cxx_std=17,
    extra_compile_args=(["-O3", "-fno-math-errno", "-funroll-loops"]
                        if unix else ["/O2"]) + STRICT_FP,
)
prep = Pybind11Extension(
    "caliper._prep",
    ["csrc/prep/prep_module.cc"] + PM_SOURCES,
    include_dirs=["csrc/prep", PM, "csrc/third_party/stim_stub"],
    cxx_std=20,
    extra_compile_args=(["-O3", "-Wno-unused-variable"] if unix else ["/O2"])
    + STRICT_FP,
)

setup(ext_modules=[core, prep])
