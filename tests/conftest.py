"""Shared pytest configuration for the CLING test suite."""

from __future__ import annotations


def pytest_addoption(parser) -> None:
    """Register custom CLI flags.

    --regen-snapshots
        Regenerate the snapshot files used by `tests/test_equivalence.py`
        instead of comparing against them. Use after an intentional
        change to the inference behaviour. Commit the regenerated files
        in `tests/data/equivalence/` together with the change.
    """
    parser.addoption(
        "--regen-snapshots",
        action="store_true",
        default=False,
        help=(
            "Regenerate equivalence-test snapshot files in "
            "tests/data/equivalence/ instead of comparing against them."
        ),
    )
