"""Coalitions as bitmasks: bit i set means model i is in the ensemble.

Main game: bits 0-7 are the 8 surrogates, so masks 1..255. The random-init
"useless model" is bit 8, so its runs (masks >= 256) never collide with
main-game IDs.
"""


def members(mask: int) -> list[int]:
    return [i for i in range(mask.bit_length()) if mask >> i & 1]


def to_mask(indices) -> int:
    return sum(1 << i for i in set(indices))


def all_masks(n: int) -> list[int]:
    """Every non-empty coalition of n players."""
    return list(range(1, 2**n))


def chunk(masks: list[int], i: int, k: int) -> list[int]:
    """Task i of k: sort by coalition size, then take every k-th mask so total
    work (which grows with coalition size) is spread evenly."""
    if not 0 <= i < k:
        raise ValueError(f"task index {i} must be in [0, {k})")
    ordered = sorted(masks, key=lambda m: (bin(m).count("1"), m))
    return ordered[i::k]


def null_masks(partners: list[int], null_bit: int) -> list[int]:
    """The null model together with every subset of its partners (incl. alone)."""
    return [1 << null_bit | to_mask(p for k, p in enumerate(partners) if r >> k & 1)
            for r in range(2 ** len(partners))]
