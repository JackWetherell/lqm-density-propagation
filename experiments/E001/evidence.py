"""Which check of an E001 run counts as its evidence, and whether it still describes the files.

One rule, used by the generator (the pilot's prerequisite), the run comparison and the report:

* The evidence of a run is its most recent check attempt, the `checks/check-NNN` directory
  with the largest number. An older PASS is never used once a newer attempt exists.
* An attempt with no readable `outcome.json` did not finish. It withdraws the run's evidence
  until a later check completes.
* A check describes the archives as they were when it ran. It stands only while the run's
  manifest still has the hash the outcome recorded and, if the check found the archives
  consistent with that manifest, they still are.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import manifest

CHECK_NAME = re.compile(r"check-(\d+)")


class EvidenceError(RuntimeError):
    """A run has no check that can be accepted as evidence. The message says why."""


def check_number(path: Path) -> int | None:
    """Return the number of a `check-NNN` directory, or None for any other name."""
    match = CHECK_NAME.fullmatch(path.name)
    return int(match.group(1)) if match else None


def latest_check(run_dir: Path) -> tuple[dict | None, Path | None, str | None]:
    """Return the outcome of the most recent check attempt, its directory and any problem.

    The outcome is None when no check exists or the latest attempt did not finish, and the
    third value then says which. Attempts are ordered by number, not by name, so `check-1000`
    follows `check-999`.
    """
    attempts = [(number, path) for path in (Path(run_dir) / "checks").glob("check-*")
                if path.is_dir() and (number := check_number(path)) is not None]
    if not attempts:
        return None, None, "no check has been run"
    _, latest = max(attempts)
    outcome_path = latest / "outcome.json"
    if not outcome_path.exists():
        return None, latest, f"{latest.name} did not finish: it has no outcome"
    try:
        outcome = json.loads(outcome_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return None, latest, f"{latest.name} has an unreadable outcome: {error}"
    if not isinstance(outcome, dict) or outcome.get("check_id") != latest.name:
        return None, latest, f"{latest.name} holds an outcome that is not its own"
    return outcome, latest, None


def stale_reasons(run_dir: Path, outcome: dict) -> list[str]:
    """Return why a finished check no longer describes the run's files. Empty when it does.

    Stale means changed since the check. A check that itself found the archives at odds with
    the manifest is not stale for that reason: it failed, and its outcome says so.
    """
    recorded = outcome.get("manifest_sha256")
    manifest_path = Path(run_dir) / "manifest.json"
    if not manifest_path.exists():
        return [] if recorded is None else ["the manifest the check recorded is gone"]
    try:
        document = manifest.load(manifest_path)
    except (OSError, ValueError, TypeError) as error:
        return [] if recorded is None else [f"the manifest cannot be read: {error}"]
    if manifest.sha256(document) != recorded:
        return ["the manifest is not the one the check recorded"]
    seen = {record["id"]: record["status"] for record in outcome.get("checks", [])}
    if seen.get("storage.manifest") != "PASS":
        return []
    return [f"the archives no longer match the manifest: {problem}"
            for problem in manifest.verify(Path(run_dir), document)[:5]]


def accepted_check(run_dir: Path, stage: str) -> dict:
    """Return the outcome of a run's latest check if it is a finished, current PASS of `stage`.

    Raises EvidenceError otherwise: no check, an unfinished latest attempt, another stage, a
    verdict other than PASS, or archives that changed since the check.
    """
    outcome, check_dir, problem = latest_check(run_dir)
    if outcome is None:
        raise EvidenceError(f"{run_dir}: {problem}")
    if outcome.get("stage") != stage or outcome.get("verdict") != "PASS":
        raise EvidenceError(f"{run_dir}: the latest check, {check_dir.name}, is not a passed stage "
                            f"{stage}: stage {outcome.get('stage')!r}, verdict "
                            f"{outcome.get('verdict')!r}")
    stale = stale_reasons(run_dir, outcome)
    if stale:
        raise EvidenceError(f"{run_dir}: {check_dir.name} no longer describes the run: "
                            + "; ".join(stale))
    return outcome
