"""Tests of the Dataset v1 pre-flight on the tiny pipeline."""

from __future__ import annotations

import json

import numpy as np
import pytest

import conftest
import recipes
import solver_idea
import v1_preflight
import v1_sampling

FAMILIES = conftest.V1_TINY_FAMILIES


@pytest.fixture
def surveyed(tiny_v1_tables):
    _, split_of = v1_sampling.read_table(tiny_v1_tables)
    pilots = ("S3", "D3")
    split_of = {**split_of, **{family: None for family in pilots}}
    return v1_preflight.survey([*FAMILIES, *pilots], split_of), split_of


def test_the_survey_admits_every_tiny_system_and_finds_nothing_shared(surveyed):
    (admissions, entries), _ = surveyed
    assert len(admissions) == len(entries) == 10
    summary = v1_preflight.summarise(admissions, entries)
    assert summary["admitted"] == summary["systems"] == 10 and summary["not_admitted"] == {}
    assert summary["leaks"]["ok"] and summary["leaks"]["duplicates"] == []
    assert summary["smallest_gap"]["gap_ha"] > 1e-4
    json.dumps(v1_preflight.blocks.strict_json(summary), allow_nan=False)  # numbers and IDs only


def test_the_initial_density_is_the_one_a_stored_trajectory_starts_from(tiny_v1, tiny_v1_tables):
    n0, admission = v1_preflight.initial_density("V1A002", "2e", "g408")
    with np.load(tiny_v1["run_dir"] / "trajectories" / "V1A002.2e.g408.Z.npz") as archive:
        stored = archive["n"][0]
    assert admission["admitted"] is True
    assert np.abs(n0 - stored).max() < 1e-9  # two separate eigensolves


def test_a_pilot_potential_under_a_new_id_is_found(surveyed, monkeypatch):
    (admissions, entries), split_of = surveyed
    monkeypatch.setitem(recipes.V1_FAMILIES, "V1X001",
                        recipes.FAMILIES["S3"]._replace(family_id="V1X001"))
    extra_admissions, extra = v1_preflight.survey(["V1X001"], {"V1X001": "test"})
    summary = v1_preflight.summarise({**admissions, **extra_admissions}, entries + extra)
    assert not summary["leaks"]["ok"]
    pairs = {tuple(sorted((pair["a"]["system_id"], pair["b"]["system_id"])))
             for pair in summary["leaks"]["duplicates"]}
    assert ("S3.1e.g408", "V1X001.1e.g408") in pairs and ("S3.2e.g408", "V1X001.2e.g408") in pairs


def test_a_rejected_ground_state_is_reported_and_left_out(tiny_v1_tables, monkeypatch):
    real = solver_idea.ground_state

    def ground(system):
        state, admission = real(system)
        if system.electrons == "ud":
            admission = {**admission, "admitted": False, "reasons": ["planted rejection"]}
        return state, admission

    monkeypatch.setattr(solver_idea, "ground_state", ground)
    admissions, entries = v1_preflight.survey(["V1S001"], {"V1S001": "train"})
    assert [entry["system_id"] for entry in entries] == ["V1S001.1e.g408"]
    summary = v1_preflight.summarise(admissions, entries)
    assert summary["not_admitted"] == {"V1S001.2e.g408": ["planted rejection"]}
    assert summary["admitted"] == 1 and summary["systems"] == 2
