"""Detector-error-model rewrites used to build the Caliper matching graphs.

`dem_with_compressed_detectors` folds every error that touches a
post-selected detector into single-detector errors on the remaining
detectors (the construction of the magic-state-cultivation paper's released
code), and `dem_with_replaced_targets` renames targets (used to turn the
logical observable into an extra detector).  Both are copied from the
production code without change, except that the compressed set is passed as
detector ids rather than as a coordinate predicate and that `sinter.group_by`
is replaced by the identical local `_group_by`.
"""
import collections
import dataclasses
import itertools
from typing import Any, Callable, DefaultDict, Iterable, TypeVar

import stim

TItem = TypeVar("TItem")


def _group_by(items, *, key):
    """sinter.group_by: dict of key -> items, in first-seen order."""
    result = {}
    for item in items:
        result.setdefault(key(item), []).append(item)
    return result


def xor_sorted(
    vals: Iterable[TItem], *, key: Callable[[TItem], Any] = lambda e: e
) -> list:
    """Sorts items and then cancels pairs of equal items.

    An item will be in the result once if it appeared an odd number of times.
    An item won't be in the result if it appeared an even number of times.
    """
    result = sorted(vals, key=key)
    n = len(result)
    skipped = 0
    k = 0
    while k + 1 < n:
        if result[k] == result[k + 1]:
            skipped += 2
            k += 2
        else:
            result[k - skipped] = result[k]
            k += 1
    if k < n:
        result[k - skipped] = result[k]
    while skipped:
        result.pop()
        skipped -= 1
    return result


@dataclasses.dataclass(frozen=True)
class Symptom:
    obs_mask: int = 0
    dets: frozenset = frozenset()

    @staticmethod
    def from_dem_targets(targets) -> 'Symptom':
        obs_mask = 0
        dets = []
        for t in targets:
            if t.is_separator():
                pass
            elif t.is_relative_detector_id():
                dets.append(t.val)
            elif t.is_logical_observable_id():
                obs_mask ^= 1 << t.val
            else:
                raise NotImplementedError(f'{t=}')
        return Symptom(obs_mask=obs_mask, dets=frozenset(xor_sorted(dets)))

    def __mul__(self, other: 'Symptom') -> 'Symptom':
        return Symptom(
            obs_mask=self.obs_mask ^ other.obs_mask,
            dets=self.dets ^ other.dets,
        )


def bernoulli_sum(p: float, q: float) -> float:
    return p * (1 - q) + q * (1 - p)


def bernoulli_combo(*,
                    errors: dict,
                    compressed_dets: frozenset,
                    max_errors: int,
                    error_size_cutoff: int,
                    detection_event_cutoff: int) -> dict:
    if max_errors == 0:
        return {}

    errors = {
        k: v
        for k, v in errors.items()
        if 1 <= len(k.dets) <= error_size_cutoff
        if not k.dets.isdisjoint(compressed_dets)
    }

    levels = [
        {},
        errors,
    ]
    while (len(levels) - 1) * 2 < max_errors:
        lvl = len(levels) + 1
        next_level: DefaultDict[Symptom, float] = collections.defaultdict(float)
        for s1, p1 in levels[-1].items():
            for s2, p2 in errors.items():
                s3: Symptom = s1 * s2
                p3: float = p1 * p2
                if len(s3.dets) <= detection_event_cutoff:
                    next_level[s3] += p3 / lvl
        if Symptom() in next_level:
            del next_level[Symptom()]
        levels.append(next_level)
    groups = [
        _group_by(level.items(), key=lambda e: e[0].dets & compressed_dets)
        for level in levels
    ]
    while len(levels) <= max_errors:
        lvl = len(levels)
        next_level = collections.defaultdict(float)
        if lvl % 2 == 0:
            g = groups[lvl // 2]
            divisor = lvl * lvl / 4
            for matches in g.values():
                for (s1, p1), (s2, p2) in itertools.combinations(matches, 2):
                    net_symptom = s1 * s2
                    net_p = p1 * p2
                    next_level[net_symptom] += net_p / divisor
        else:
            k1 = lvl // 2
            k2 = lvl - lvl // 2
            g1 = groups[k1]
            g2 = groups[k2]
            divisor = k1 * k2
            for det_key, matches1 in g1.items():
                matches2 = g2.get(det_key)
                if matches2 is None:
                    continue
                for s1, p1 in matches1:
                    for s2, p2 in matches2:
                        net_symptom = s1 * s2
                        net_p = p1 * p2
                        next_level[net_symptom] += net_p / divisor
        levels.append(next_level)

    total = collections.defaultdict(lambda: collections.defaultdict(float))
    for level in levels:
        for s, p in level.items():
            if len(s.dets) == 1 and s.dets.isdisjoint(compressed_dets):
                d, = s.dets
                total[d][s.obs_mask] += p

    result = {}
    for d, obs_p in total.items():
        obs, p = max(obs_p.items(), key=lambda e: e[1])
        result[d] = obs, p

    return result


def dem_with_compressed_detectors(
        dem: stim.DetectorErrorModel,
        compressed_dets: frozenset,
        max_compressed_errors: int,
        error_size_cutoff: int,
        detection_event_cutoff: int,
) -> stim.DetectorErrorModel:
    """Fold the errors touching `compressed_dets` (detector ids) away.

    Production passes a coordinate predicate and evaluates it as
    ``frozenset(d for d in range(dem.num_detectors) if pred(d2c.get(d, ())))``;
    the caller here evaluates the same set (or takes it from the user)."""
    out_dem = stim.DetectorErrorModel()
    compressed_dets = frozenset(int(d) for d in compressed_dets
                                if int(d) < dem.num_detectors)
    if not compressed_dets:
        return dem

    dem = dem.flattened()
    error_sets: DefaultDict[Symptom, float] = collections.defaultdict(float)
    for inst in dem:
        if inst.type != 'error':
            out_dem.append(inst)
            continue
        targets = inst.targets_copy()
        if not any(d.is_relative_detector_id() and d.val in compressed_dets
                   for d in targets):
            out_dem.append(inst)
            continue
        symptom = Symptom.from_dem_targets(targets)
        error_sets[symptom] = bernoulli_sum(error_sets[symptom],
                                            inst.args_copy()[0])

    combos = bernoulli_combo(
        errors=error_sets,
        compressed_dets=compressed_dets,
        max_errors=max_compressed_errors,
        error_size_cutoff=error_size_cutoff,
        detection_event_cutoff=detection_event_cutoff,
    )

    for det, (obs, p) in combos.items():
        targets = [stim.target_relative_detector_id(det)]
        while obs:
            k = obs.bit_length() - 1
            targets.append(stim.target_logical_observable_id(k))
            obs ^= 1 << k
        out_dem.append('error', p, targets)

    for det in compressed_dets:
        out_dem.append('error', 0.5, [stim.target_relative_detector_id(det)])

    return out_dem


def dem_with_replaced_targets(
        dem: stim.DetectorErrorModel,
        replacements: dict,
) -> stim.DetectorErrorModel:
    new_dem = stim.DetectorErrorModel()

    dem = dem.flattened()
    for instruction in dem:
        old_targets = instruction.targets_copy()
        args = instruction.args_copy()
        new_targets = [replacements.get(t, t) for t in old_targets]

        # Delete targets mapped to None
        if any(t is None for t in new_targets):
            new_targets = [t for t in new_targets if t is not None]
            # Fix separator issues created by removing the target.
            while new_targets and new_targets[0].is_separator():
                new_targets.pop(0)
            while new_targets and new_targets[-1].is_separator():
                new_targets.pop()
            for k in range(len(new_targets) - 1)[::-1]:
                if new_targets[k].is_separator() and \
                        new_targets[k + 1].is_separator():
                    new_targets.pop(k + 1)
            if old_targets and not new_targets:
                continue

        new_targets = [t for t in new_targets if t is not None]
        if instruction.type == 'error':
            new_dem.append(instruction.type, args, new_targets)
        elif instruction.type == 'logical_observable' or \
                instruction.type == 'detector':
            obs = [t for t in new_targets if t.is_logical_observable_id()]
            det = [t for t in new_targets if t.is_relative_detector_id()]
            if obs:
                new_dem.append('logical_observable', [], obs)
            if det:
                new_dem.append('detector', args, det)
        else:
            raise NotImplementedError(f'{instruction=}')

    return new_dem
