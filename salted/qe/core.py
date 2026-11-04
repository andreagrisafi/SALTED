"""Minimal radial-basis primitives used by the QE auxiliary-basis builder.

The original QE prototype contained a complete, independently evaluable RI-basis
framework. SALTED already owns field evaluation and reconstruction; only radial
indexing is needed to construct the atomic-product basis.
"""

from collections.abc import Callable, Sequence


def normalize_n_max(n_max: int | Sequence[int], l_max: int) -> list[int]:
    """Return a validated number of radial functions for every ``l`` channel."""
    if isinstance(n_max, int):
        values = [n_max] * (l_max + 1)
    else:
        values = [int(value) for value in n_max]
        if len(values) != l_max + 1:
            raise ValueError(
                f"n_max must contain l_max + 1 ({l_max + 1}) entries, got {len(values)}"
            )
    if any(value < 0 for value in values):
        raise ValueError(f"n_max entries must be non-negative, got {values}")
    return values


def enumerate_nl_pairs(n_max_by_l: Sequence[int]) -> list[tuple[int, int]]:
    """Enumerate ``(n, l)`` with SALTED's n-slow/l-fast ordering."""
    return [
        (n, l)
        for n in range(1, max(n_max_by_l, default=0) + 1)
        for l, n_l in enumerate(n_max_by_l)
        if n <= n_l
    ]


class RadialFunctions:
    """Indexed collection of atom-centred radial callables.

    Three-dimensional RI evaluation is handled by SALTED's shared Gaussian
    density-fitting machinery; this class only owns radial data and indexing.
    """

    def __init__(
        self,
        species: str,
        origin: tuple[float, float, float],
        n_max: int | Sequence[int],
        l_max: int,
    ):
        self.species = species
        self.origin = tuple(float(value) for value in origin)
        self.l_max = int(l_max)
        self.n_max = normalize_n_max(n_max, self.l_max)
        self._nl_pairs = enumerate_nl_pairs(self.n_max)
        self._nl_to_idx = {nl: idx for idx, nl in enumerate(self._nl_pairs)}
        self.radials: list[Callable] = []

    def __len__(self) -> int:
        return len(self._nl_pairs)

    def running_to_lexographic_index(self, idx: int) -> tuple[int, int]:
        try:
            return self._nl_pairs[idx]
        except IndexError as exc:
            raise IndexError(f"radial index out of range: {idx}") from exc

    def lexographic_to_running_index(self, index: tuple[int, int]) -> int:
        try:
            return self._nl_to_idx[index]
        except KeyError as exc:
            raise ValueError(
                f"invalid radial index {index} for n_max={self.n_max}"
            ) from exc
