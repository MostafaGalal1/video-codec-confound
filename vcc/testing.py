"""Builders for test data, shared across test modules.

This lives inside the package rather than in `tests/` on purpose. Importing one
test module from another (`from tests.test_metrics import ...`) only resolves
when the project root happens to be on `sys.path`, which depends on how pytest
was invoked and on nothing else in the environment claiming the name `tests`.
That assumption held locally and broke on Colab. `vcc.testing` is unambiguous
wherever `vcc` itself is importable.
"""

from __future__ import annotations

from .metrics import ItemOutcome


def outcomes(pattern: str, prefix: str = "i") -> tuple[ItemOutcome, ...]:
    """Build outcomes from a string of '1' (correct) and '0' (wrong).

    >>> [o.correct for o in outcomes("101")]
    [True, False, True]
    """
    if any(character not in "01" for character in pattern):
        raise ValueError(f"pattern must contain only '0' and '1', got {pattern!r}")
    return tuple(
        ItemOutcome(item_id=f"{prefix}{position}", correct=character == "1")
        for position, character in enumerate(pattern)
    )


def nested_outcomes(n_correct: int, total: int = 100) -> tuple[ItemOutcome, ...]:
    """Outcomes where the first `n_correct` of `total` items are correct.

    Nesting correctness this way makes the discordant count between two such
    sets exactly the difference in their scores, which keeps expected McNemar
    p-values hand-checkable in tests.
    """
    if not 0 <= n_correct <= total:
        raise ValueError(f"n_correct {n_correct} outside 0..{total}")
    return outcomes("1" * n_correct + "0" * (total - n_correct))
