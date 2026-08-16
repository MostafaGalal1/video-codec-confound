"""Check that models scored in separate passes read the same re-encoded files.

Models evaluated together in one `run_streaming` call share a single decode, so
their inputs are identical by construction. Models evaluated in separate calls —
the usual way to fit several models onto one GPU — do not have that guarantee:
if the re-encoded files are deleted, or the runtime restarts, the second pass
rebuilds them, and every cross-model claim silently rests on ffmpeg being
bit-reproducible.

Retaining the files removes the assumption. Hashing them proves it held.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

# Files are read in chunks so a large corpus does not have to fit in memory.
_CHUNK_BYTES = 1 << 20

Fingerprint = dict[str, str]


@dataclass(frozen=True)
class IdentityReport:
    """Whether every model saw the same encoded inputs."""

    n_files: int
    n_models: int
    differing: tuple[str, ...]

    @property
    def identical(self) -> bool:
        return len(self.differing) == 0

    def describe(self) -> str:
        if self.identical:
            return (
                f"{self.n_models} model(s) read identical inputs "
                f"({self.n_files} encoded file(s))."
            )
        listed = ", ".join(self.differing[:5])
        suffix = ", ..." if len(self.differing) > 5 else ""
        return (
            f"MISMATCH: {len(self.differing)} of {self.n_files} encoded file(s) "
            f"differ between models: {listed}{suffix}"
        )


def _digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_BYTES), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def fingerprint_encodings(root: Path) -> Fingerprint:
    """Map each encoded file's path, relative to `root`, to its SHA-256.

    Keys are relative so that snapshots taken from different roots stay
    comparable. A missing root yields an empty mapping rather than raising: a
    pass that encoded nothing is not itself an error, and `compare_fingerprints`
    is what decides whether the absence matters.
    """
    if not root.is_dir():
        return {}
    return {
        str(path.relative_to(root)): _digest(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def compare_fingerprints(snapshots: dict[str, Fingerprint]) -> IdentityReport:
    """Compare one snapshot per model, taken after that model finished.

    A file counts as differing if its digest varies across models *or* if it is
    absent for some of them — a file that vanished between passes breaks the
    pairing just as surely as one whose contents changed.
    """
    if not snapshots:
        raise ValueError("need at least one model's fingerprints to compare")

    every_path = sorted({path for snapshot in snapshots.values() for path in snapshot})
    differing = tuple(
        path
        for path in every_path
        if len({snapshot.get(path) for snapshot in snapshots.values()}) > 1
    )
    return IdentityReport(
        n_files=len(every_path),
        n_models=len(snapshots),
        differing=differing,
    )
