"""Isolated adapter layer for `lixinqi/rp_expr` joint sequence folding.

Canonicalizes both the shared Primitive ID vocabulary and the body order passed to
`RpExprParser` before scattering per-body count dictionaries back to their original
sequence positions, guaranteeing exact permutation and A/B swap symmetry.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Protocol

from .execution_data import ElementT, is_valid_element
from .metric_types import MultiSetFeature, SeqFeature

RP_EXPR_INSTALL_HINT = (
    "StructuralDiff requires `lixinqi/rp_expr` "
    "(install optional extra `rp-expr`: "
    "`pip install 'rp-expr @ git+https://github.com/lixinqi/rp_expr.git'`)"
)


class RpExprUnavailableError(RuntimeError):
    """Raised when `lixinqi/rp_expr` is required but not installed."""


class RpExprAdapter(Protocol):
    """Protocol converting N ordered sequences into N per-body MultiSetFeatures."""

    def sequences_to_multisets(
        self,
        sequences: Sequence[SeqFeature],
    ) -> list[MultiSetFeature[int]]:
        """Jointly parse sequences and extract per-body token occurrence dicts."""
        ...


def _element_sort_key(elem: ElementT) -> tuple[int, int | str]:
    if isinstance(elem, int):
        return (0, elem)
    return (1, elem)


def _encode_with_canonical_shared_vocab(
    sequences: Sequence[Sequence[ElementT]],
) -> list[list[int]]:
    """Map elements from all sequences into a canonical order-independent Primitive ID dict."""
    unique_elems: set[tuple[int, int | str]] = set()
    for seq_idx, seq in enumerate(sequences):
        for elem_idx, elem in enumerate(seq):
            if not is_valid_element(elem):
                raise TypeError(
                    f"Sequence {seq_idx} element {elem_idx} must be str or int (not bool), "
                    f"got {type(elem).__name__}"
                )
            unique_elems.add(_element_sort_key(elem))

    vocab = {key: prim_id for prim_id, key in enumerate(sorted(unique_elems))}
    return [[vocab[_element_sort_key(elem)] for elem in seq] for seq in sequences]


class LixinqiRpExprAdapter:
    """Adapter delegating to `lixinqi/rp_expr` (`f17de53f+`, deterministic int64 conv1d).

    Contract:
      - Canonical unified Primitive ID vocabulary across all sequences in a call.
      - Joint parsing with `window_size=8` and `fold_policy="default"`, sorting non-empty
        bodies canonically before folding so `StructuralDiff` is strictly symmetric under
        input permutation and A/B exchange.
      - Calls `get_unique_symbols_in_lets(expr)` ONCE on the joint expression, returning
        `list[dict[TokenId, int]]` (per-body non-root reachable TokenId counts).
      - Scatters each dictionary back to its original sequence index as a
        `MultiSetFeature(elem2counts=...)`, preserving empty sequences as `{}`.
    """

    def __init__(
        self,
        *,
        window_size: int = 8,
        fold_policy: str = "default",
        cache_size: int = 256,
    ) -> None:
        self.window_size = window_size
        self.fold_policy = fold_policy
        self.cache_size = max(0, int(cache_size))
        self._cache: OrderedDict[
            tuple[tuple[int, ...], ...],
            tuple[dict[int, int], ...],
        ] = OrderedDict()

    def sequences_to_multisets(
        self,
        sequences: Sequence[SeqFeature],
    ) -> list[MultiSetFeature[int]]:
        try:
            from rp_expr import RpExprParser, get_unique_symbols_in_lets
        except ImportError as exc:
            raise RpExprUnavailableError(RP_EXPR_INSTALL_HINT) from exc

        encoded_all = _encode_with_canonical_shared_vocab(sequences)
        non_empty_indices = [idx for idx, seq in enumerate(encoded_all) if len(seq) > 0]
        if not non_empty_indices:
            return [MultiSetFeature(elem2counts={}) for _ in sequences]

        # Canonical body order ensures identical joint motif folding under sequence permutation.
        ordered_entries = sorted(
            ((encoded_all[idx], idx) for idx in non_empty_indices),
            key=lambda item: item[0],
        )
        canonical_seqs = [entry[0] for entry in ordered_entries]

        cache_key: tuple[tuple[int, ...], ...] | None = None
        cached_dicts: tuple[dict[int, int], ...] | None = None
        if self.cache_size > 0:
            cache_key = tuple(tuple(seq) for seq in canonical_seqs)
            cached_dicts = self._cache.get(cache_key)
            if cached_dicts is not None:
                self._cache.move_to_end(cache_key)

        if cached_dicts is None:
            parser = RpExprParser(window_size=self.window_size, fold_policy=self.fold_policy)
            expr, _token_id2primitive_id = parser(canonical_seqs)
            per_body_dicts = get_unique_symbols_in_lets(expr)

            if not isinstance(per_body_dicts, list) or not all(
                isinstance(item, Mapping) for item in per_body_dicts
            ):
                raise RuntimeError(
                    "Incompatible `rp_expr.get_unique_symbols_in_lets` return type: expected "
                    "list[dict[TokenId, int]] (lixinqi/rp_expr >= f17de53f), "
                    f"got {type(per_body_dicts).__name__}"
                )
            if len(per_body_dicts) != len(canonical_seqs):
                raise RuntimeError(
                    f"rp_expr returned mismatched body count: expected {len(canonical_seqs)}, "
                    f"got {len(per_body_dicts)}"
                )

            cached_dicts = tuple(
                {int(tok): int(cnt) for tok, cnt in raw_counts.items()}
                for raw_counts in per_body_dicts
            )
            if cache_key is not None:
                self._cache[cache_key] = cached_dicts
                if len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)

        result: list[MultiSetFeature[int]] = [MultiSetFeature(elem2counts={}) for _ in sequences]
        for body_pos, (_encoded_seq, orig_idx) in enumerate(ordered_entries):
            result[orig_idx] = MultiSetFeature(elem2counts=dict(cached_dicts[body_pos]))

        return result


def is_rp_expr_available() -> bool:
    """Return True if `lixinqi/rp_expr` is importable in the current environment."""
    try:
        import rp_expr  # noqa: F401
    except ImportError:
        return False
    return True
