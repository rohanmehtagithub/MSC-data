# Caliper

Practical, mid-circuit post-selection in magic state cultivation.

This package computes the Caliper score of the paper [The Practical Cost of Magic State Cultivation](https://arxiv.org/abs/2610.06828) (arXiv:2610.06828) for each shot of a stim circuit.

## Install

    pip install .

Requires a C++20 compiler. The dependencies are numpy, scipy, stim, pymatching and numba.

## Example

```python
import stim
import caliper

circuit = stim.Circuit.generated(
    "surface_code:rotated_memory_z", distance=3, rounds=4,
    after_clifford_depolarization=2e-3, before_measure_flip_probability=2e-3)

# post-selected: detectors that discard a shot when they fire.
# hidden: detectors measured after the decision point (default: the
# non-post-selected detectors with the largest time coordinate).
cal = caliper.Caliper(circuit, postselected=[0, 1, 2, 3])

dets = circuit.compile_detector_sampler().sample(10_000, bit_packed=True)
s = cal.score(dets, bit_packed=True)

tau = 5.0
accepted = s.kept & (s.R >= tau)
```

`score` takes one shot or a batch, as booleans or bit-packed (`bit_packed=True`, stim's layout). It returns `R` (the score), `tstar` (t*), `kept` (no post-selected detector fired) and `fallback` (see Limitations); `R` and `tstar` are NaN on discarded shots. `closed_gap=True` also returns the closed-boundary gap |w1 - w0| of the full record. `threads=n` runs the C++ stages on n threads.

Without `postselected`, a detector is post-selected when it has no coordinates or a fourth coordinate greater than zero, the convention of the cultivation circuits. Without `hidden`, the hidden detectors are the remaining detectors with the largest time coordinate; if the circuit has post-decision detectors at earlier times, pass `hidden` explicitly.

## The score

At the decision point the hidden detectors are not yet measured. A completion h assigns them values. For each completion, w_0(h) is the weight of the minimum-weight correction and w_1(h) the weight of the opposing minimum-weight correction, the best correction in the other logical class. Caliper starts from the most likely completion h_0 and expands completions one flip of a hidden detector at a time, to depth k = `max_depth` (5); a neighbor is queued only if it passes the admission test, i.e. its lower bound on w_1 is at most its parent's w_1. Over the table of completions found, the score is

    R = log T - log F,   T = sum_h (exp(-w_0(h)) + exp(-w_1(h))),   F = sum_h exp(-w_1(h)),

and a shot is accepted when R >= tau. t* is the smallest w_1 in the table. All weights are in nats.

## Limitations

- The fast path (C++) handles at most 63 detection events per completion and at most 512 hidden detectors. Other shots run on the interpreted Python/numba path and give the same numbers (`Scores.fallback` marks them).
- On colour-code cultivation circuits most kept shots exceed 63 detection events. On the end-to-end d1=3 circuit 68% of kept shots fall back, and each takes about three times as long as a shot the C++ path finishes (about 1.2 ms against 0.4 ms on an M-series Mac; on the f=3 surface-code circuit a shot takes about 40 us).
- One logical observable. The matching graph keeps only graphlike error mechanisms: after the errors on post-selected detectors are folded away, errors with more than two detection events (the observable counted as one) are dropped.
- The distance table has (N+1)^2 doubles for N graph nodes (37 MB at N = 2163), built at construction.
- `mode='fast'` sums the score in a different order: t* is unchanged and R moves by at most 2e-12 nats; it is about 1.9 times faster than `mode='exact'` (the default, bitwise the published score).
- Compiler: an earlier version of the search ran 1.8x slower in the epilogue when built with conda clang 14 instead of Apple clang 15. The current code runs at the same speed with both on an M-series Mac (2026-12-08). To choose the compiler, set `CC` and `CXX` before `pip install .`.

## Tests and benchmarks

    pip install ".[test]"
    pytest
    python benchmarks/bench.py

## How to cite

```bibtex
@misc{mehta2026practical,
  title  = {The practical cost of magic state cultivation},
  author = {Mehta, Rohan and Menon, Varun and Zhou, Hengyun and
            Lukin, Mikhail D. and Bonilla Ataides, J. Pablo},
  year   = {2026},
  eprint = {2610.06828},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph}
}
```

## License

The Caliper code is under the license of this repository, CC BY 4.0 (see [LICENSE](../LICENSE)). The PyMatching sources in `csrc/third_party/pymatching` keep their Apache-2.0 license; see [NOTICE](NOTICE).
