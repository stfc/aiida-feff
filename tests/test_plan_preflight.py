"""Tests for input resolution (``plan``) and ``preflight``.

Both entry points are pure: they read inputs and report, so most tests here
build *unstored* nodes and assert that nothing reaches the database. Physics
checks use a real BCC-Fe supercell whose cluster sizes and inscribed radius are
known analytically (see ``tests/conftest.py``).

The error and warning tables describe each case as ``changes`` applied to a
valid input set (see ``apply``): ``None`` deletes a key, plain values become the
matching AiiDA node, a dict under ``parameters`` / ``trajectory`` builds those
nodes, a callable is used as-is, and ``PY`` stands for the python code.
"""

from __future__ import annotations

import dataclasses
import json
import math
from unittest import mock

import numpy as np
import pytest
from aiida import orm
from aiida.engine import run_get_node

from aiida_feff import preflight as preflight_module
from aiida_feff.data.parameters import FeffParameters
from aiida_feff.plan import EnsemblePlan, Issue, resolve_ensemble_plan
from aiida_feff.preflight import PreflightReport, preflight
from aiida_feff.workflows.ensemble import EnsembleExafsWorkChain
from tests.conftest import BCC_FE_A, bcc_supercell_positions

PY = "python_code"
NAN, INF = math.nan, math.inf

# Helpers


def node_count() -> int:
    return orm.QueryBuilder().append(orm.Node).count()


def make_params(**changes) -> FeffParameters:
    return FeffParameters(dict={"edge": "K", "radius": 4.0, "absorbing_atom": 0, **changes})


def make_invalid_params(**changes) -> FeffParameters:
    """FeffParameters whose content fails ``validate`` (the constructor would raise)."""
    params = make_params()
    params.set_dict({**params.get_dict(), **changes})
    return params


def make_trajectory(*, positions, cells, symbols, steps=None) -> orm.TrajectoryData:
    """An unstored TrajectoryData; ``None`` leaves that piece out entirely."""
    traj = orm.TrajectoryData()
    for name, value in (("positions", positions), ("cells", cells), ("steps", steps)):
        if value is not None:
            traj.set_array(name, np.asarray(value))
    if symbols is not None:
        traj.base.attributes.set("symbols", list(symbols))
    return traj


def bcc_trajectory(n_frames=12, reps=3, scales=None) -> orm.TrajectoryData:
    """Noise-free BCC-Fe trajectory; ``scales`` isotropically strains each frame (NPT-like)."""
    eq, cell = bcc_supercell_positions(reps)
    scales = np.ones(n_frames) if scales is None else np.asarray(scales, dtype=float)
    return make_trajectory(
        positions=eq[None] * scales[:, None, None],
        cells=cell[None] * scales[:, None, None],
        symbols=["Fe"] * len(eq),
        steps=np.arange(n_frames),
    )


def make_structure(symbols, a=BCC_FE_A, cell=None) -> orm.StructureData:
    """Cubic cell with the first atoms of the BCC basis (+ one face site)."""
    s = orm.StructureData(cell=np.eye(3) * a if cell is None else cell)
    sites = [(0.0, 0.0, 0.0), (a / 2, a / 2, a / 2), (a / 2, 0.0, 0.0)]
    for symbol, position in zip(symbols, sites, strict=False):
        s.append_atom(position=position, symbols=symbol)
    return s


def make_disordered_structure(a=BCC_FE_A) -> orm.StructureData:
    s = orm.StructureData(cell=np.eye(3) * a)
    s.append_atom(position=(0.0, 0.0, 0.0), symbols=["Fe", "Co"], weights=[0.5, 0.5])
    s.append_atom(position=(a / 2, a / 2, a / 2), symbols="Fe")
    return s


def fe_with(*atoms) -> dict:
    """One-frame ``structures`` mapping: Fe at the origin of a 10 Å cube plus ``atoms``."""
    s = orm.StructureData(cell=np.eye(3) * 10.0)
    s.append_atom(position=(0, 0, 0), symbols="Fe")
    for symbol, position in atoms:
        s.append_atom(position=position, symbols=symbol)
    return {"frame_000000": s}


def frames(first, second) -> dict:
    return {"frame_000000": first, "frame_000001": second}


def codes(issues) -> list[str]:
    return [issue.code for issue in issues]


def by_code(issues, code) -> Issue:
    (match,) = [i for i in issues if i.code == code]
    return match


def builder_from(inputs):
    builder = EnsembleExafsWorkChain.get_builder()
    for key, value in inputs.items():
        setattr(builder, key, value)
    return builder


def to_node(value):
    for kind, node in ((bool, orm.Bool), (int, orm.Int), (float, orm.Float), (list, orm.List)):
        if isinstance(value, kind):
            return node(value)
    return orm.Dict(value) if isinstance(value, dict) else value


def apply(inputs, python_code, changes) -> dict:
    for key, value in changes.items():
        if value is None:
            inputs.pop(key)
        elif value == PY:
            inputs[key] = python_code
        elif callable(value):
            inputs[key] = value()
        elif key == "parameters":
            inputs[key] = make_invalid_params(**value)
        elif key == "trajectory" and isinstance(value, dict):
            inputs[key] = make_trajectory(**value)
        else:
            inputs[key] = to_node(value)
    return inputs


def resolve(inputs, python_code, changes):
    return resolve_ensemble_plan(apply(inputs, python_code, changes))


def grid(code, key, *values) -> dict:
    return {f"{code}-{key}-{v!r}": ({key: v}, [code]) for v in values}


@pytest.fixture()
def feff_code(aiida_localhost):
    return orm.InstalledCode(
        label="feff-plan", computer=aiida_localhost, filepath_executable="/opt/feff/feff8l"
    )


@pytest.fixture()
def python_code(aiida_localhost):
    return orm.InstalledCode(
        label="python-plan", computer=aiida_localhost, filepath_executable="/usr/bin/python3"
    )


@pytest.fixture()
def inputs(feff_code):
    """Valid inputs: 12 noise-free frames of a 54-atom BCC-Fe cell (inscribed radius 4.3 Å)."""
    return {"code": feff_code, "parameters": make_params(), "trajectory": bcc_trajectory()}


@pytest.fixture()
def structure_inputs(feff_code):
    """Valid inputs on the ``structures`` route: two 2-atom Fe frames."""
    return {
        "code": feff_code,
        "parameters": make_params(absorbing_atom=1),
        "structures": frames(make_structure(["Fe", "Fe"]), make_structure(["Fe", "Fe"])),
    }


# No side effects


class TestPurity:
    def test_nothing_is_stored_for_valid_inputs(self, inputs):
        before = node_count()
        resolve_ensemble_plan(inputs)
        report = preflight(inputs)
        assert report.ok
        assert report.errors == ()
        assert node_count() == before
        assert not any(node.is_stored for node in inputs.values())

    def test_nothing_is_stored_for_failing_inputs(self, inputs):
        inputs["step_ids"] = orm.List([999])
        before = node_count()
        assert not preflight(inputs).ok
        assert node_count() == before

    def test_builder_is_not_mutated_and_gets_no_defaults_filled_in(self, inputs):
        builder = builder_from(inputs)
        before = builder._inputs(prune=True)
        assert preflight(builder).ok
        after = builder._inputs(prune=True)
        assert set(after) == set(before)
        assert not {"sample_interval", "path_cw_threshold"} & set(after)

    def test_builder_and_dict_give_the_same_report(self, inputs):
        assert preflight(builder_from(inputs)).to_dict() == preflight(inputs).to_dict()

    @pytest.mark.parametrize("bad", [None, "inputs", 3, [("code", 1)]])
    @pytest.mark.parametrize("entry_point", [resolve_ensemble_plan, preflight])
    def test_non_mapping_raises_type_error(self, entry_point, bad):
        with pytest.raises(TypeError, match="mapping or ProcessBuilder"):
            entry_point(bad)

    def test_bad_values_in_a_valid_container_are_reported_not_raised(self):
        report = preflight({})
        assert not report.ok
        assert {"missing_code", "missing_parameters", "no_structure_source"} <= set(
            codes(report.errors)
        )


# Errors and warnings from plan resolution

FRAME = {
    "positions": np.zeros((3, 2, 3)),
    "cells": np.tile(np.eye(3) * 5, (3, 1, 1)),
    "symbols": ["Fe", "Fe"],
}


def traj(**changes) -> dict:
    return {"trajectory": {**FRAME, **changes}}


TRAJECTORY_ERRORS = {
    # schema and types
    "unknown-input": ({"bogus": 1}, ["unknown_input"]),
    "missing-code": ({"code": None}, ["missing_code"]),
    "missing-parameters": ({"parameters": None}, ["missing_parameters"]),
    "wrong-node-type": ({"trajectory": 1}, ["invalid_input_type"]),
    "no-source": ({"trajectory": None}, ["no_structure_source"]),
    **grid("invalid_parameters", "parameters", {"radius": NAN}, {"radius": INF}, {"s02": NAN}),
    "unknown-parameter-key": ({"parameters": {"rpath": 5.0}}, ["invalid_parameters"]),
    # trajectory integrity
    "missing-positions": (traj(positions=None), ["trajectory_missing_positions"]),
    "missing-cells": (traj(cells=None), ["trajectory_missing_cells"]),
    "missing-symbols": (traj(symbols=None), ["trajectory_missing_symbols"]),
    **{
        f"bad-positions-{name}": (traj(positions=positions), ["trajectory_bad_positions"])
        for name, positions in {
            "2d": np.zeros((4, 3)),
            "not-xyz": np.zeros((4, 2, 2)),
            "nan": np.full((3, 2, 3), NAN),
            "inf": np.full((3, 2, 3), INF),
        }.items()
    },
    "frames-with-no-atoms": (traj(positions=np.zeros((3, 0, 3)), symbols=[]), ["empty_structure"]),
    "symbols-count-mismatch": (
        traj(positions=np.zeros((3, 4, 3))),
        ["trajectory_symbols_mismatch"],
    ),
    "cells-count-mismatch": (traj(positions=np.zeros((4, 2, 3))), ["trajectory_cells_mismatch"]),
    **{
        f"degenerate-cell-{name}": (traj(cells=np.tile(cell, (3, 1, 1))), ["degenerate_cell"])
        for name, cell in {
            "zero": np.zeros((3, 3)),
            "nan": np.full((3, 3), NAN),
            "flat": np.diag([5.0, 5.0, 0.0]),
        }.items()
    },
    "step-ids-without-steps-array": (
        {**traj(), "step_ids": [0]},
        ["trajectory_missing_steps"],
    ),
    # frame selection
    "empty-step-ids": ({"step_ids": []}, ["empty_step_ids"]),
    **grid("invalid_step_ids", "step_ids", [0.5], [2.0], [True], [0, "1"]),
    "unknown-step-ids": ({"step_ids": [1, 999]}, ["unknown_step_ids"]),
    **grid("invalid_sample_interval", "sample_interval", 0, -3),
    # execution mode, paths and options
    "batch-size-below-one": ({"batch_size": 0, "python_code": PY}, ["invalid_batch_size"]),
    "n-workers-below-one": (
        {"batch_size": 2, "n_workers": 0, "python_code": PY},
        ["invalid_n_workers"],
    ),
    "batch-requires-python-code": ({"batch_size": 2}, ["batch_requires_python_code"]),
    "paths-require-python-code": ({"path_cw_threshold": 0.0}, ["paths_require_python_code"]),
    **{
        f"invalid_path_cw_threshold-{v}": (
            {"path_cw_threshold": v, "python_code": PY},
            ["invalid_path_cw_threshold"],
        )
        for v in (NAN, INF, -INF)
    },
    **grid("invalid_path_r_bin", "path_r_bin", 0.0, -0.15, NAN, INF),
    **grid("invalid_options", "options", {"bogus_option": 1}, {"max_wallclock_seconds": "soon"}),
    # absorber
    **grid(
        "absorber_unresolved",
        "parameters",
        *({"absorbing_atoms": v} for v in (-1, [0, -1], "Fe:-1", "Fe:", [], "Cu", [0, 1000])),
        *({"absorbing_atom": v} for v in (-1, 1000, 1.5, True)),
    ),
}


def second_frame(make) -> dict:
    return {"structures": lambda: frames(make_structure(["Fe"] * 2), make())}


STRUCTURE_ERRORS = {
    "empty-mapping": ({"structures": lambda: {}}, ["no_structure_source"]),
    "disordered": (second_frame(make_disordered_structure), ["disordered_structure"]),
    "no-atoms": (second_frame(lambda: orm.StructureData(cell=np.eye(3))), ["empty_structure"]),
    "zero-volume-cell": (
        second_frame(lambda: make_structure(["Fe"] * 2, cell=np.zeros((3, 3)))),
        ["degenerate_cell"],
    ),
    "non-string-key": ({"structures": lambda: {1: make_structure(["Fe"])}}, ["invalid_input_type"]),
    "wrong-node-type": ({"structures": lambda: {"frame_0": orm.Int(1)}}, ["invalid_input_type"]),
    "one-wrong-node": (
        {"structures": lambda: {"a": make_structure(["Fe"]), "b": orm.Int(1)}},
        ["invalid_input_type"],
    ),
    "not-a-mapping": ({"structures": lambda: [make_structure(["Fe"])]}, ["invalid_input_type"]),
    **{
        f"invalid_potential_structure-{name}": (
            {"precompute_potentials": True, "potential_structure": make},
            ["invalid_potential_structure"],
        )
        for name, make in {
            "too-few-atoms": lambda: make_structure(["Fe"]),
            "degenerate-cell": lambda: make_structure(["Fe"] * 2, cell=np.zeros((3, 3))),
            "disordered": make_disordered_structure,
        }.items()
    },
}

TRAJECTORY_WARNINGS = {
    **{
        f"batch-option-{name}-without-batch-size": ({name: value}, ["batch_option_ignored"])
        for name, value in [("clean_scratch", True), ("stream_chunk_size", 5), ("n_workers", 2)]
    },
    "sample-interval-beside-step-ids": (
        {"step_ids": [0, 1], "sample_interval": 2},
        ["input_ignored"],
    ),
    "duplicate-step-ids": ({"step_ids": [1, 1, 2]}, ["duplicate_step_ids"]),
    "absorbing-atom-beside-absorbing-atoms": (
        {"parameters": {"absorbing_atom": 5, "absorbing_atoms": [0, 1]}},
        ["absorbing_atom_ignored"],
    ),
    "batch-options-are-fine-in-batch-mode": (
        {"batch_size": 4, "python_code": PY, "clean_scratch": True, "n_workers": 2},
        [],
    ),
}

STRUCTURE_WARNINGS = {
    "step-ids": ({"step_ids": [0]}, ["input_ignored"]),
    "sample-interval": ({"sample_interval": 2}, ["input_ignored"]),
    "unused-potential-structure": (
        {"potential_structure": lambda: make_structure(["Fe"])},
        ["input_ignored"],
    ),
    "potential-structure-without-precompute": (
        {"potential_structure": lambda: make_structure(["Fe"] * 2), "precompute_potentials": False},
        ["input_ignored"],
    ),
    "valid-potential-structure": (
        {"precompute_potentials": True, "potential_structure": lambda: make_structure(["Fe"] * 2)},
        [],
    ),
}


def table(rows):
    return pytest.mark.parametrize(("changes", "expected"), rows.values(), ids=rows.keys())


@table(TRAJECTORY_ERRORS)
def test_trajectory_errors(inputs, python_code, changes, expected):
    _, errors, _ = resolve(inputs, python_code, changes)
    assert codes(errors) == expected


@table(STRUCTURE_ERRORS)
def test_structure_errors(structure_inputs, python_code, changes, expected):
    _, errors, _ = resolve(structure_inputs, python_code, changes)
    assert codes(errors) == expected


@table(TRAJECTORY_WARNINGS)
def test_trajectory_warnings(inputs, python_code, changes, expected):
    _, errors, warnings = resolve(inputs, python_code, changes)
    assert (errors, codes(warnings)) == ((), expected)


@table(STRUCTURE_WARNINGS)
def test_structure_warnings(structure_inputs, python_code, changes, expected):
    _, errors, warnings = resolve(structure_inputs, python_code, changes)
    assert (errors, codes(warnings)) == ((), expected)


@pytest.mark.parametrize(
    ("changes", "code", "field", "text"),
    [
        ({"bogus": 1}, "unknown_input", "bogus", ""),
        ({"trajectory": 1}, "invalid_input_type", "trajectory", "TrajectoryData"),
        ({"step_ids": [1, 999]}, "unknown_step_ids", None, "999"),
        ({"path_cw_threshold": 0.0}, "paths_require_python_code", "python_code", ""),
        ({"options": {"bogus_option": 1}}, "invalid_options", None, "Invalid scheduler options"),
        ({"parameters": {"rpath": 5.0}}, "invalid_parameters", None, "radius"),
    ],
)
def test_issues_name_their_field_and_cause(inputs, python_code, changes, code, field, text):
    _, errors, _ = resolve(inputs, python_code, changes)
    issue = by_code(errors, code)
    assert field in (None, issue.field)
    assert text in issue.message


def test_plain_dict_is_not_feff_parameters(inputs):
    inputs["parameters"] = orm.Dict({"edge": "K", "radius": 4.0})
    assert codes(resolve_ensemble_plan(inputs)[1]) == ["invalid_input_type"]


def test_both_structure_sources(inputs, structure_inputs):
    inputs["structures"] = structure_inputs["structures"]
    assert codes(resolve_ensemble_plan(inputs)[1]) == ["both_structure_sources"]


@pytest.mark.parametrize(("missing", "has_plan"), [("code", True), ("parameters", False)])
def test_only_the_parameters_are_needed_for_a_plan(inputs, missing, has_plan):
    del inputs[missing]
    assert (resolve_ensemble_plan(inputs)[0] is not None) is has_plan
    report = preflight(inputs)
    assert (report.plan is not None) is has_plan
    if not has_plan:
        assert report.notes == ()


@pytest.mark.filterwarnings("ignore::aiida.common.warnings.AiidaDeprecationWarning")
def test_batch_requires_an_installed_code(inputs, python_code):
    inputs |= {"batch_size": orm.Int(2), "python_code": python_code}
    inputs["code"] = mock.Mock(spec=orm.InstalledCode, filepath_executable=None)
    assert codes(resolve_ensemble_plan(inputs)[1]) == ["batch_requires_installed_code"]


def test_only_selected_frames_need_a_usable_cell(inputs):
    eq, cell = bcc_supercell_positions(3)
    cells = np.tile(cell, (4, 1, 1))
    cells[1] = np.nan
    inputs["trajectory"] = make_trajectory(
        positions=np.tile(eq, (4, 1, 1)), cells=cells, symbols=["Fe"] * len(eq), steps=np.arange(4)
    )
    inputs["sample_interval"] = orm.Int(2)
    assert resolve_ensemble_plan(inputs)[1] == ()
    inputs["sample_interval"] = orm.Int(1)
    assert codes(resolve_ensemble_plan(inputs)[1]) == ["degenerate_cell"]


def test_absorber_must_exist_in_every_frame(structure_inputs):
    structure_inputs["structures"] = frames(make_structure(["Fe"]), make_structure(["Fe", "Fe"]))
    plan, errors, _ = resolve_ensemble_plan(structure_inputs)
    assert plan is None
    issue = by_code(errors, "absorber_unresolved")
    assert "frame 0" in issue.message
    assert issue.field == "structures"


@pytest.mark.parametrize(
    ("params", "expected_errors", "element"),
    [
        ({"absorbing_atom": 0, "exclude_hydrogen": True}, ["absorber_is_hydrogen"], None),
        ({"absorbing_atom": 0}, [], "H"),
        ({"absorbing_atom": 1, "exclude_hydrogen": True}, [], "Fe"),
    ],
    ids=["h-excluded", "h-kept", "fe-with-h-excluded"],
)
def test_hydrogen_absorber(
    structure_inputs, generate_h_bearing_structure, params, expected_errors, element
):
    structure_inputs["structures"] = {"frame_000000": generate_h_bearing_structure()}
    structure_inputs["parameters"] = make_params(**params)
    plan, errors, _ = resolve_ensemble_plan(structure_inputs)
    assert codes(errors) == expected_errors
    assert plan is None if element is None else plan.absorber_element == element


@pytest.mark.parametrize(
    ("change", "sites"),
    [({"absorbing_atoms": "Fe:0,2,4"}, (0, 2, 4)), ({"absorbing_atoms": [0, 3]}, (0, 3))],
)
def test_absorber_specs_select_exactly_those_sites(inputs, change, sites):
    inputs["parameters"] = make_params(**change)
    assert resolve_ensemble_plan(inputs)[0].site_indices == sites


# Frame selection and plan contents


class TestFrameSelection:
    def test_sample_interval_picks_every_nth_frame(self, inputs):
        inputs["sample_interval"] = orm.Int(3)
        plan, _, _ = resolve_ensemble_plan(inputs)
        assert plan.selection_mode == "sample_interval"
        assert plan.frame_indices == (0, 3, 6, 9)
        assert (plan.n_frames, plan.sample_interval, plan.step_ids) == (4, 3, None)

    def test_step_ids_win_and_pick_frames_in_trajectory_order(self, inputs):
        inputs |= {"step_ids": orm.List([7, 2, 5]), "sample_interval": orm.Int(2)}
        plan, _, _ = resolve_ensemble_plan(inputs)
        assert plan.selection_mode == "step_ids"
        assert plan.step_ids == (7, 2, 5)
        assert plan.frame_indices == (2, 5, 7)
        assert plan.sample_interval is None

    def test_numpy_integer_step_ids_are_accepted(self, inputs):
        inputs["step_ids"] = orm.List([np.int64(5), np.int32(2)])
        plan, errors, _ = resolve_ensemble_plan(inputs)
        assert errors == ()
        assert plan.step_ids == (5, 2)
        assert all(type(s) is int for s in plan.step_ids)

    def test_structure_labels_sort_by_trailing_integer(self, structure_inputs):
        structure_inputs["structures"] = {
            f"frame_{i}": make_structure(["Fe", "Fe"]) for i in (10, 2, 1)
        }
        plan, errors, _ = resolve_ensemble_plan(structure_inputs)
        assert errors == ()
        assert plan.frame_labels == ("frame_1", "frame_2", "frame_10")
        assert plan.selection_mode == "structures"
        assert plan.frame_indices is None


class TestEnsemblePlan:
    def test_trajectory_plan_fields(self, inputs):
        inputs["parameters"] = make_params(absorbing_atoms=[0, 1], s02=0.9)
        plan, _, _ = resolve_ensemble_plan(inputs)
        assert isinstance(plan, EnsemblePlan)
        expected = {
            "source": "trajectory",
            "n_frames": 12,
            "n_sites": 2,
            "site_indices": (0, 1),
            "n_feff_runs": 24,
            "n_jobs": 24,
            "absorber_element": "Fe",
            "edge": "K",
            "radius": 4.0,
            "exclude_hydrogen": False,
            "execution_mode": "serial",
            "batch_size": None,
            "store_paths": False,
            "path_cw_threshold": -1.0,
            "path_r_bin": 0.15,
            "precompute_potentials": False,
            "frame_labels": None,
            "atoms_per_cluster": None,  # filled in by preflight only
        }
        assert {key: getattr(plan, key) for key in expected} == expected
        assert preflight(inputs).plan.atoms_per_cluster == 15

    def test_structure_plan_fields(self, structure_inputs):
        plan, _, _ = resolve_ensemble_plan(structure_inputs)
        assert (plan.source, plan.n_frames, plan.n_sites, plan.site_indices) == (
            "structures",
            2,
            1,
            (1,),
        )
        assert (plan.absorber_spec, plan.n_feff_runs) == (1, 2)

    def test_n_feff_runs_is_frames_times_sites(self, inputs):
        inputs["parameters"] = make_params(absorbing_atoms="Fe:0,1,2")
        inputs["sample_interval"] = orm.Int(4)
        plan, _, _ = resolve_ensemble_plan(inputs)
        assert (plan.n_frames, plan.n_sites, plan.n_feff_runs) == (3, 3, 9)

    @pytest.mark.parametrize(("batch_size", "n_jobs"), [(1, 24), (5, 5), (8, 3), (24, 1), (100, 1)])
    def test_batch_mode_rounds_jobs_up(self, inputs, python_code, batch_size, n_jobs):
        inputs["parameters"] = make_params(absorbing_atoms=[0, 1])
        inputs |= {"batch_size": orm.Int(batch_size), "python_code": python_code}
        plan, errors, _ = resolve_ensemble_plan(inputs)
        assert errors == ()
        assert (plan.execution_mode, plan.batch_size, plan.n_feff_runs) == ("batch", batch_size, 24)
        assert plan.n_jobs == n_jobs

    def test_paths_are_stored_for_a_non_negative_threshold(self, inputs, python_code):
        inputs |= {"path_cw_threshold": orm.Float(5.0), "python_code": python_code}
        plan, _, _ = resolve_ensemble_plan(inputs)
        assert (plan.store_paths, plan.path_cw_threshold) == (True, 5.0)

    def test_defaults_used_lists_everything_omitted(self, inputs):
        inputs["parameters"] = FeffParameters(dict={"edge": "K", "radius": 4.0})
        plan, _, _ = resolve_ensemble_plan(inputs)
        assert dict(plan.defaults_used) == {
            "sample_interval": 1,
            "absorbing_atom": 0,
            "path_cw_threshold": -1.0,
            "path_r_bin": 0.15,
            "precompute_potentials": False,
        }

    def test_defaults_used_is_empty_when_everything_is_set(self, inputs):
        inputs |= {
            "sample_interval": orm.Int(2),
            "path_cw_threshold": orm.Float(-1.0),
            "path_r_bin": orm.Float(0.15),
            "precompute_potentials": orm.Bool(False),
        }
        assert dict(resolve_ensemble_plan(inputs)[0].defaults_used) == {}

    def test_defaults_used_ignores_sample_interval_when_it_is_not_used(
        self, inputs, structure_inputs
    ):
        inputs["step_ids"] = orm.List([0, 1])
        for given in (inputs, structure_inputs):
            assert "sample_interval" not in resolve_ensemble_plan(given)[0].defaults_used


# Preflight physics checks


class TestClusterCensus:
    @pytest.mark.parametrize(
        ("radius", "atoms"),
        [
            (2.6, 9),  # absorber + 8 nearest neighbours at sqrt(3)/2 a = 2.485 Å
            (4.0, 15),  # + 6 at 2.87 Å; the 12 atoms at 4.06 Å lie outside
            (5.5, 59),  # + 12 + 24 + 8 from shells at 4.06, 4.76 and 4.97 Å
        ],
    )
    def test_bcc_fe_cluster_sizes(self, inputs, radius, atoms):
        inputs["parameters"] = make_params(radius=radius)
        report = preflight(inputs)
        assert report.ok
        assert report.plan.atoms_per_cluster == atoms

    def test_exclude_hydrogen_changes_the_cluster_count(self, structure_inputs):
        structure_inputs["structures"] = fe_with(("H", (1.5, 0, 0)), ("Fe", (0, 2.0, 0)))
        structure_inputs["parameters"] = make_params(radius=3.0)
        keep = preflight(structure_inputs)
        structure_inputs["parameters"] = make_params(radius=3.0, exclude_hydrogen=True)
        drop = preflight(structure_inputs)

        assert (keep.plan.atoms_per_cluster, drop.plan.atoms_per_cluster) == (3, 2)
        assert any("Hydrogen is excluded" in note for note in drop.notes)
        assert not any("Hydrogen is excluded" in note for note in keep.notes)

    def test_radius_below_nearest_neighbour_distance_has_no_scatterers(self, inputs):
        inputs["parameters"] = make_params(radius=2.0)
        report = preflight(inputs)
        assert codes(report.errors) == ["cluster_has_no_scatterers"]
        assert report.plan.atoms_per_cluster == 1

    def test_only_hydrogen_neighbours_with_exclude_hydrogen(self, structure_inputs):
        structure_inputs["structures"] = fe_with(("H", (1.0, 0, 0)), ("H", (0, 1.0, 0)))
        structure_inputs["parameters"] = make_params(radius=3.0, exclude_hydrogen=True)
        assert codes(preflight(structure_inputs).errors) == ["cluster_has_no_scatterers"]
        structure_inputs["parameters"] = make_params(radius=3.0)
        kept = preflight(structure_inputs)
        assert kept.ok
        assert kept.plan.atoms_per_cluster == 3


class TestPeriodicImages:
    @pytest.mark.parametrize(
        ("reps", "radius", "warns"),
        [
            (2, 2.8, False),
            (2, BCC_FE_A, False),  # exactly the inscribed radius: still unique images
            (2, 2.9, True),
            (3, 4.0, False),
            (3, 4.4, True),
            (4, 5.5, False),
        ],
    )
    def test_warns_only_beyond_the_inscribed_radius(self, inputs, reps, radius, warns):
        inputs |= {
            "parameters": make_params(radius=radius),
            "trajectory": bcc_trajectory(reps=reps),
        }
        report = preflight(inputs)
        assert report.ok
        assert ("periodic_image_cluster" in codes(report.warnings)) is warns

    def test_message_reports_the_inscribed_radius_and_repeated_sites(self, inputs):
        inputs["trajectory"] = bcc_trajectory(reps=2)
        issue = by_code(preflight(inputs).warnings, "periodic_image_cluster")
        assert "2.870 Å" in issue.message
        assert "repeated site(s)" in issue.message

    def test_smallest_inscribed_radius_of_all_frames_is_used(self, inputs):
        # A 3x3x3 cell (inscribed 4.3 Å) that shrinks to 0.8x: 3.4 Å < 4.0 Å radius.
        inputs["trajectory"] = bcc_trajectory(scales=np.linspace(1.0, 0.8, 12))
        assert "periodic_image_cluster" in codes(preflight(inputs).warnings)


class TestEnsembleWarnings:
    @pytest.mark.parametrize(
        ("n_frames", "warns"),
        [(1, False), (2, True), (5, True), (9, True), (10, False), (11, False)],
    )
    def test_few_snapshots(self, inputs, n_frames, warns):
        inputs["trajectory"] = bcc_trajectory(n_frames=n_frames)
        report = preflight(inputs)
        assert ("few_snapshots" in codes(report.warnings)) is warns
        assert report.ok

    def test_few_snapshots_counts_selected_frames_not_trajectory_length(self, inputs):
        inputs["sample_interval"] = orm.Int(4)  # 12 frames -> 3 selected
        assert "few_snapshots" in codes(preflight(inputs).warnings)

    def test_varying_cell_warns(self, inputs):
        inputs["trajectory"] = bcc_trajectory(scales=1 + 0.01 * np.arange(12))
        assert "cell_varies" in codes(preflight(inputs).warnings)

    @pytest.mark.parametrize(
        ("n_frames", "absorber", "warns"),
        [
            (2001, {"absorbing_atom": 0}, True),
            (2000, {"absorbing_atom": 0}, False),
            (1001, {"absorbing_atoms": "Fe"}, True),
        ],
    )
    def test_large_fanout(self, inputs, n_frames, absorber, warns):
        eq, cell = bcc_supercell_positions(1)
        inputs["parameters"] = make_params(radius=2.8, **absorber)
        inputs["trajectory"] = make_trajectory(
            positions=np.tile(eq, (n_frames, 1, 1)),
            cells=np.tile(cell, (n_frames, 1, 1)),
            symbols=["Fe", "Fe"],
            steps=np.arange(n_frames),
        )
        report = preflight(inputs)
        assert ("large_fanout" in codes(report.warnings)) is warns
        if warns:
            message = by_code(report.warnings, "large_fanout").message
            assert f"{report.plan.n_feff_runs} FEFF runs" in message

    def test_absorber_species_varies_between_frames(self, structure_inputs):
        # The absorber is resolved on the last frame; frame 0 has Co at that index.
        structure_inputs["structures"] = frames(
            make_structure(["Fe", "Co"]), make_structure(["Fe", "Fe"])
        )
        report = preflight(structure_inputs)
        assert report.ok
        assert "first: 0" in by_code(report.warnings, "absorber_species_varies").message

    @pytest.mark.parametrize(
        ("second_frame", "potential_structure", "warns"),
        [
            (["Fe", "Co"], None, True),
            (["Fe", "Fe"], ["Fe", "Co"], True),
            (["Fe", "Fe"], ["Fe", "Fe"], False),
        ],
        ids=["frames-differ", "potential-structure-differs", "matching"],
    )
    def test_precompute_composition(
        self, structure_inputs, second_frame, potential_structure, warns
    ):
        structure_inputs["structures"] = frames(
            make_structure(["Fe", "Fe"]), make_structure(second_frame)
        )
        structure_inputs["precompute_potentials"] = orm.Bool(True)
        if potential_structure:
            structure_inputs["potential_structure"] = make_structure(potential_structure)
        report = preflight(structure_inputs)
        assert ("precompute_composition_differs" in codes(report.warnings)) is warns

    def test_notes_describe_the_cost(self, inputs, python_code):
        inputs |= {
            "batch_size": orm.Int(5),
            "python_code": python_code,
            "precompute_potentials": orm.Bool(True),
            "parameters": make_params(absorbing_atoms=[0, 1]),
        }
        notes = preflight(inputs).notes
        assert any("2 potentials-only FEFF run(s)" in note for note in notes)
        assert any("Batch mode submits 5 FeffBatchCalculation job(s)" in n for n in notes)


class TestPreflightRobustness:
    def test_cluster_census_failure_is_a_warning(self, inputs, monkeypatch):
        def broken(*args, **kwargs):
            raise RuntimeError("pymatgen exploded")

        monkeypatch.setattr(preflight_module, "_cluster_census", broken)
        report = preflight(inputs)
        assert report.ok
        assert codes(report.warnings) == ["cluster_census_failed"]
        assert report.plan.atoms_per_cluster is None

    def test_internal_errors_become_an_issue_not_an_exception(self, inputs, monkeypatch):
        def broken(*args, **kwargs):
            raise RuntimeError("bug")

        monkeypatch.setattr(preflight_module, "resolve_ensemble_context", broken)
        report = preflight(inputs)
        assert not report.ok
        assert codes(report.errors) == ["validation_internal_error"]
        assert "bug" in report.errors[0].message
        assert (report.plan, report.notes) == (None, ())


# Serialisation


def strict_json(report: PreflightReport) -> dict:
    return json.loads(json.dumps(report.to_dict(), allow_nan=False))


class TestReportSerialisation:
    def test_valid_report(self, inputs):
        data = strict_json(preflight(inputs))
        assert (data["ok"], data["errors"]) == (True, [])
        assert data["plan"]["n_frames"] == 12
        assert data["plan"]["atoms_per_cluster"] == 15
        assert data["plan"]["defaults_used"]["sample_interval"] == 1

    def test_report_with_issues(self, inputs):
        inputs["step_ids"] = orm.List([999, 0.5])
        data = strict_json(preflight(inputs))
        assert data["ok"] is False
        assert {e["code"] for e in data["errors"]} == {"invalid_step_ids"}
        assert data["plan"] is None

    @pytest.mark.parametrize("value", [NAN, INF, -INF])
    def test_non_finite_threshold_serialises_as_null(self, inputs, python_code, value):
        inputs |= {"path_cw_threshold": orm.Float(value), "python_code": python_code}
        report = preflight(inputs)
        assert codes(report.errors) == ["invalid_path_cw_threshold"]
        assert not math.isfinite(report.plan.path_cw_threshold)
        plan = strict_json(report)["plan"]
        assert (plan["path_cw_threshold"], plan["store_paths"]) == (None, False)

    def test_numpy_values_serialise_to_plain_json_types(self, inputs):
        numpy_plan = dataclasses.replace(
            preflight(inputs).plan,
            n_frames=np.int64(12),
            radius=np.float64(4.0),
            site_indices=(np.int64(0),),
            frame_indices=tuple(np.arange(3)),
            path_cw_threshold=np.float64("nan"),
            absorber_spec=np.int64(0),
        )
        report = PreflightReport(
            errors=(Issue("x", "y"),), warnings=(), plan=numpy_plan, notes=("n",)
        )
        plan = strict_json(report)["plan"]
        assert (plan["n_frames"], plan["radius"], plan["absorber_spec"]) == (12, 4.0, 0)
        assert (plan["site_indices"], plan["frame_indices"]) == ([0], [0, 1, 2])
        assert plan["path_cw_threshold"] is None

    def test_numpy_step_ids_serialise(self, inputs):
        inputs["step_ids"] = orm.List([np.int64(1), np.int64(3)])
        plan = strict_json(preflight(inputs))["plan"]
        assert (plan["step_ids"], plan["frame_indices"]) == ([1, 3], [1, 3])


# The workchain's own spec validator


class TestWorkChainValidator:
    @pytest.fixture()
    def namespace(self):
        return EnsembleExafsWorkChain.spec().inputs

    def test_errors_are_joined_into_one_message(self, inputs, namespace):
        inputs |= {"path_r_bin": orm.Float(0.0), "bogus": orm.Int(1)}
        message = EnsembleExafsWorkChain._validate_inputs(inputs, namespace)
        assert "path_r_bin" in message
        assert "bogus" in message
        assert "; " in message

    def test_validator_agrees_with_preflight(self, inputs, namespace):
        inputs["step_ids"] = orm.List([999])
        message = EnsembleExafsWorkChain._validate_inputs(inputs, namespace)
        assert message == "; ".join(issue.message for issue in preflight(inputs).errors)

    def test_validator_ignores_preflight_only_warnings(self, inputs, namespace):
        inputs["trajectory"] = bcc_trajectory(n_frames=3)
        assert preflight(inputs).warnings
        assert EnsembleExafsWorkChain._validate_inputs(inputs, namespace) is None

    @pytest.mark.parametrize(
        ("changes", "match"),
        [
            ({"path_r_bin": 0.0}, "path_r_bin"),
            ({"path_r_bin": NAN}, "path_r_bin"),
            ({"batch_size": 2}, "python_code"),
            ({"path_cw_threshold": 0.0}, "python_code"),
            ({"step_ids": [999]}, "Unknown trajectory step IDs"),
            ({"sample_interval": 0}, "sample_interval"),
            ({"options": {"bogus_option": 1}}, "Invalid scheduler options"),
            ({"parameters": {"radius": NAN}}, "radius"),
        ],
    )
    def test_invalid_inputs_are_rejected_before_the_process_is_created(
        self, inputs, python_code, changes, match
    ):
        apply(inputs, python_code, changes)
        before = node_count()
        with pytest.raises(ValueError, match=match):
            run_get_node(EnsembleExafsWorkChain, **inputs)
        assert node_count() == before

    def test_short_frame_is_rejected_upfront(self, structure_inputs):
        structure_inputs["structures"] = frames(make_structure(["Fe"]), make_structure(["Fe"] * 2))
        with pytest.raises(ValueError, match="does not exist in frame 0"):
            run_get_node(EnsembleExafsWorkChain, **structure_inputs)
