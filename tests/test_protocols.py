"""Tests for named protocols and ``get_builder_from_protocol``.

Builders are never stored here: a protocol builder must be inspectable and
editable before anything reaches the provenance graph. Input validation rules
themselves live in ``test_plan_preflight.py``; this file covers what the
builder factory adds on top of them.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from aiida import orm

from aiida_feff import protocols
from aiida_feff.data.parameters import FeffParameters
from aiida_feff.plan import resolve_ensemble_plan
from aiida_feff.preflight import preflight
from aiida_feff.protocols import DEFAULT_PROTOCOL, PROTOCOLS, Protocol, get_protocol, list_protocols
from aiida_feff.workflows.ensemble import EnsembleExafsWorkChain

NAMES = ["fast", "moderate", "precise"]


def node_count() -> int:
    return orm.QueryBuilder().append(orm.Node).count()


def build(code, **kwargs):
    """``EnsembleExafsWorkChain.get_builder_from_protocol`` with absorber 0 at the K edge."""
    kwargs.setdefault("absorber", 0)
    kwargs.setdefault("edge", "K")
    return EnsembleExafsWorkChain.get_builder_from_protocol(code, **kwargs)


def params_of(builder) -> dict:
    return builder.parameters.get_dict()


@pytest.fixture()
def feff_code(aiida_localhost):
    return orm.InstalledCode(
        label="feff-proto", computer=aiida_localhost, filepath_executable="/opt/feff/feff8l"
    )


@pytest.fixture()
def python_code(aiida_localhost):
    return orm.InstalledCode(
        label="python-proto", computer=aiida_localhost, filepath_executable="/usr/bin/python3"
    )


@pytest.fixture()
def trajectory(generate_trajectory):
    """12 noise-free frames of a 128-atom BCC-Fe cell (inscribed radius 5.74 Å)."""
    return generate_trajectory(n_frames=12, reps=4, sigma=0.0)


@pytest.fixture()
def two_structures(generate_structure):
    return [generate_structure(), generate_structure()]


# The protocol catalogue


class TestCatalogue:
    def test_protocols_are_listed_cheapest_first(self):
        assert list_protocols() == NAMES
        radii = [PROTOCOLS[name].parameters["radius"] for name in NAMES]
        assert radii == [4.0, 5.5, 8.0]

    def test_default_protocol(self):
        assert DEFAULT_PROTOCOL == "moderate"

    @pytest.mark.parametrize(
        ("name", "radius"), [("fast", 4.0), ("moderate", 5.5), ("precise", 8.0)]
    )
    def test_description_quotes_the_cluster_radius(self, name, radius):
        assert f"{radius} Å" in get_protocol(name).description

    @pytest.mark.parametrize("name", NAMES)
    def test_parameters_are_valid_and_leave_absorber_and_edge_to_the_caller(self, name):
        parameters = PROTOCOLS[name].parameters
        assert not {"edge", "absorbing_atom", "absorbing_atoms"} & set(parameters)
        # "No SCF card" is a physics choice, so the key must be present even when None.
        assert "scf" in parameters
        params = FeffParameters(dict={**parameters, "edge": "K", "absorbing_atom": 0})
        assert params.spectrum_type == "EXAFS"
        assert params.radius == parameters["radius"]

    @pytest.mark.parametrize("name", NAMES)
    def test_get_protocol_returns_the_named_protocol(self, name):
        assert isinstance(get_protocol(name), Protocol)
        assert get_protocol(name) is PROTOCOLS[name]

    @pytest.mark.parametrize("name", NAMES)
    def test_to_dict_is_strict_json(self, name):
        proto = get_protocol(name)
        data = json.loads(json.dumps(proto.to_dict(), allow_nan=False))
        assert data["name"] == name
        assert data["parameters"] == dict(proto.parameters)
        assert data["precompute_potentials"] is False
        assert data["description"] == proto.description

    @pytest.mark.parametrize(
        ("typo", "suggestion"),
        [("moderat", "moderate"), ("fats", "fast"), ("Precise", "precise"), ("precice", "precise")],
    )
    def test_typo_suggests_the_closest_protocol(self, typo, suggestion):
        with pytest.raises(ValueError, match=f"Did you mean '{suggestion}'") as exc:
            get_protocol(typo)
        assert f"Available: {NAMES}" in str(exc.value)

    def test_unrelated_name_lists_the_choices_without_a_suggestion(self):
        with pytest.raises(ValueError, match="Unknown protocol") as exc:
            get_protocol("zzzzzz")
        assert "Did you mean" not in str(exc.value)
        assert "moderate" in str(exc.value)


# Builders from a trajectory or structures


class TestBuilderFromTrajectory:
    def test_defaults_to_the_moderate_protocol(self, feff_code, trajectory):
        builder = build(feff_code, trajectory=trajectory)
        assert params_of(builder) == {
            **get_protocol("moderate").parameters,
            "edge": "K",
            "absorbing_atom": 0,
        }
        assert builder.metadata.label == "exafs-moderate"

    @pytest.mark.parametrize("name", NAMES)
    def test_protocol_selects_the_parameters(self, feff_code, trajectory, name):
        builder = build(feff_code, trajectory=trajectory, edge="L3", protocol=name)
        assert params_of(builder) == {
            **get_protocol(name).parameters,
            "edge": "L3",
            "absorbing_atom": 0,
        }
        assert builder.metadata.label == f"exafs-{name}"
        assert builder.precompute_potentials.value is get_protocol(name).precompute_potentials

    def test_builder_is_attached_unstored_and_ready_to_submit(self, feff_code, trajectory):
        before = node_count()
        builder = build(feff_code, trajectory=trajectory)
        assert builder.code is feff_code
        assert builder.trajectory is trajectory
        assert "structures" not in builder._inputs(prune=True)
        assert not builder.parameters.is_stored
        assert not builder.precompute_potentials.is_stored
        assert not trajectory.is_stored
        assert node_count() == before
        assert preflight(builder).ok

    @pytest.mark.parametrize(("name", "atoms"), [("fast", 15), ("moderate", 59), ("precise", 169)])
    def test_protocol_cluster_sizes_for_bcc_fe(self, feff_code, trajectory, name, atoms):
        builder = build(feff_code, trajectory=trajectory, protocol=name)
        assert preflight(builder).plan.atoms_per_cluster == atoms

    def test_metadata_description(self, feff_code, trajectory):
        description = build(feff_code, trajectory=trajectory, protocol="fast").metadata.description
        assert "protocol 'fast'" in description
        assert get_protocol("fast").description in description
        assert "Overrides: none." in description
        assert "aiida-feff" in description
        assert "md-exafs" in description

    def test_module_function_delegates_to_the_workchain_classmethod(self, feff_code, trajectory):
        kwargs = {"trajectory": trajectory, "absorber": 1, "edge": "K", "protocol": "fast"}
        direct = EnsembleExafsWorkChain.get_builder_from_protocol(feff_code, **kwargs)
        via_module = protocols.get_builder_from_protocol(feff_code, **kwargs)
        assert params_of(via_module) == params_of(direct)
        assert via_module.metadata.label == direct.metadata.label
        assert via_module.trajectory is trajectory


class TestBuilderFromStructures:
    def test_sequence_gets_generated_labels(self, feff_code, two_structures):
        builder = build(feff_code, structures=two_structures)
        assert list(builder.structures) == ["frame_000000", "frame_000001"]
        assert builder.structures["frame_000000"] is two_structures[0]
        assert builder.structures["frame_000001"] is two_structures[1]
        assert "trajectory" not in builder._inputs(prune=True)

    def test_mapping_keeps_its_labels(self, feff_code, two_structures):
        structures = {"ten": two_structures[0], "twenty": two_structures[1]}
        builder = build(feff_code, structures=structures)
        assert list(builder.structures) == ["ten", "twenty"]
        assert builder.structures["twenty"] is two_structures[1]

    def test_builder_passes_preflight_and_stays_unstored(self, feff_code, two_structures):
        before = node_count()
        builder = build(feff_code, structures=two_structures, absorber=1)
        assert preflight(builder).ok
        plan, errors, _ = resolve_ensemble_plan(builder)
        assert errors == ()
        assert (plan.source, plan.n_frames, plan.site_indices) == ("structures", 2, (1,))
        assert not any(s.is_stored for s in two_structures)
        assert node_count() == before

    def test_none_sample_interval_is_accepted_with_structures(self, feff_code, two_structures):
        builder = build(feff_code, structures=two_structures, overrides={"sample_interval": None})
        assert "sample_interval" not in builder._inputs(prune=True)
        assert preflight(builder).ok


# Absorber forms


class TestAbsorberForms:
    @pytest.mark.parametrize("absorber", [0, 3, np.int64(2), np.int32(1)])
    def test_integer_selects_one_site(self, feff_code, trajectory, absorber):
        params = params_of(build(feff_code, trajectory=trajectory, absorber=absorber))
        assert params["absorbing_atom"] == int(absorber)
        assert type(params["absorbing_atom"]) is int
        assert "absorbing_atoms" not in params

    @pytest.mark.parametrize(
        ("absorber", "stored"),
        [
            ("Fe", "Fe"),
            ("Fe:0,1", "Fe:0,1"),
            ([0, 1], [0, 1]),
            ((0, 1), [0, 1]),
            ([np.int64(0), np.int64(3)], [0, 3]),
        ],
    )
    def test_multi_site_forms_use_absorbing_atoms(self, feff_code, trajectory, absorber, stored):
        params = params_of(build(feff_code, trajectory=trajectory, absorber=absorber))
        assert params["absorbing_atoms"] == stored
        assert "absorbing_atom" not in params
        if isinstance(stored, list):
            assert all(type(i) is int for i in stored)

    @pytest.mark.parametrize(
        ("absorber", "n_sites"), [("Fe", 128), ("Fe:0,1", 2)], ids=["element", "indexed-element"]
    )
    def test_element_forms_resolve_in_the_plan(self, feff_code, trajectory, absorber, n_sites):
        plan, _, _ = resolve_ensemble_plan(
            build(feff_code, trajectory=trajectory, absorber=absorber)
        )
        assert plan.n_sites == n_sites
        assert plan.absorber_element == "Fe"

    @pytest.mark.parametrize(
        ("absorber", "match"),
        [
            (True, "absorber must be"),
            (False, "absorber must be"),
            (-1, "non-negative"),
            (np.int64(-2), "non-negative"),
            ([0, -1], "non-negative"),
            ("Fe:-1", "non-negative"),
            ("Fe:", "no indices after ':'"),
            ("", "must not be empty"),
            ([], "must not be empty"),
            ([True], "must be integers"),
            ([0.5], "must be integers"),
            (1.5, "int, str, or list"),
            (None, "int, str, or list"),
            (1000, "out of range"),
            ("Cu", "Cu"),
        ],
    )
    def test_rejected_forms(self, feff_code, trajectory, absorber, match):
        with pytest.raises(ValueError, match=match):
            build(feff_code, trajectory=trajectory, absorber=absorber)

    def test_invalid_edge_is_rejected(self, feff_code, trajectory):
        with pytest.raises(ValueError, match="edge must be one of"):
            build(feff_code, trajectory=trajectory, edge="Q")


# Overrides


class TestOverrides:
    def test_parameters_merge_over_the_protocol_and_keep_its_other_cards(
        self, feff_code, trajectory
    ):
        builder = build(
            feff_code,
            trajectory=trajectory,
            protocol="fast",
            overrides={"parameters": {"radius": 3.0, "s02": 0.9, "exclude_hydrogen": True}},
        )
        assert params_of(builder) == {
            **get_protocol("fast").parameters,
            "radius": 3.0,
            "s02": 0.9,
            "exclude_hydrogen": True,
            "edge": "K",
            "absorbing_atom": 0,
        }

    def test_scalar_dict_and_list_ports_are_coerced(self, feff_code, trajectory, python_code):
        builder = build(
            feff_code,
            trajectory=trajectory,
            overrides={
                "sample_interval": np.int64(2),
                "path_cw_threshold": 5,
                "python_code": python_code,
                "step_ids": [0, 2],
                "options": {"max_wallclock_seconds": 600},
                "batch_size": 2,
                "precompute_potentials": True,
            },
        )
        assert isinstance(builder.sample_interval, orm.Int)
        assert builder.sample_interval.value == 2
        assert type(builder.sample_interval.value) is int
        assert isinstance(builder.path_cw_threshold, orm.Float)
        assert builder.path_cw_threshold.value == 5.0
        assert builder.python_code is python_code
        assert isinstance(builder.step_ids, orm.List)
        assert builder.step_ids.get_list() == [0, 2]
        assert isinstance(builder.options, orm.Dict)
        assert builder.options.get_dict() == {"max_wallclock_seconds": 600}
        assert isinstance(builder.batch_size, orm.Int)
        assert builder.batch_size.value == 2
        assert isinstance(builder.precompute_potentials, orm.Bool)
        assert builder.precompute_potentials.value is True

    def test_coerced_inputs_flow_into_the_plan(self, feff_code, trajectory, python_code):
        before = node_count()
        builder = build(
            feff_code,
            trajectory=trajectory,
            absorber=[0, 1],
            overrides={
                "step_ids": [4, 2],
                "batch_size": 2,
                "python_code": python_code,
                "path_cw_threshold": 0,
            },
        )
        plan, errors, _ = resolve_ensemble_plan(builder)
        assert errors == ()
        assert plan.step_ids == (4, 2)
        assert plan.frame_indices == (2, 4)
        assert (plan.execution_mode, plan.n_feff_runs, plan.n_jobs) == ("batch", 4, 2)
        assert plan.store_paths is True
        assert preflight(builder).ok
        assert node_count() == before

    def test_overrides_are_recorded_in_the_description(self, feff_code, trajectory):
        builder = build(
            feff_code,
            trajectory=trajectory,
            overrides={"sample_interval": 2, "parameters": {"radius": 4.0, "s02": 0.9}},
        )
        assert (
            "Overrides: parameters.radius, parameters.s02, sample_interval."
            in builder.metadata.description
        )


# Rejection


class TestRejection:
    def test_unknown_protocol(self, feff_code, trajectory):
        with pytest.raises(ValueError, match="Did you mean 'fast'"):
            build(feff_code, trajectory=trajectory, protocol="fats")

    @pytest.mark.parametrize(
        ("override", "match"),
        [
            ({"step_ids": [999]}, "Unknown trajectory step IDs"),
            ({"sample_interval": 0}, "sample_interval must be >= 1"),
            ({"batch_size": 2}, "python_code"),
            ({"path_cw_threshold": 0.0}, "path_cw_threshold"),
        ],
    )
    def test_plan_errors_surface_as_value_errors(self, feff_code, trajectory, override, match):
        with pytest.raises(ValueError, match=match):
            build(feff_code, trajectory=trajectory, overrides=override)

    def test_unknown_override_key_lists_the_valid_ones(self, feff_code, trajectory):
        with pytest.raises(ValueError, match=r"Unknown override key\(s\) \['bogus'\]") as exc:
            build(feff_code, trajectory=trajectory, overrides={"bogus": 1})
        assert "sample_interval" in str(exc.value)

    @pytest.mark.parametrize("key", ["code", "trajectory", "structures", "metadata"])
    def test_explicit_arguments_cannot_be_overridden(self, feff_code, trajectory, key):
        with pytest.raises(ValueError, match="cannot be passed in overrides"):
            build(feff_code, trajectory=trajectory, overrides={key: {}})

    @pytest.mark.parametrize("key", ["edge", "absorbing_atom", "absorbing_atoms"])
    def test_absorber_and_edge_cannot_hide_in_parameters(self, feff_code, trajectory, key):
        with pytest.raises(ValueError, match="must be passed as keyword arguments"):
            build(feff_code, trajectory=trajectory, overrides={"parameters": {key: 1}})

    @pytest.mark.parametrize("bad", [[("radius", 4.0)], "radius=4", 5])
    def test_parameters_must_be_a_mapping(self, feff_code, trajectory, bad):
        with pytest.raises(ValueError, match="must be a mapping"):
            build(feff_code, trajectory=trajectory, overrides={"parameters": bad})

    @pytest.mark.parametrize("key", ["step_ids", "sample_interval"])
    def test_trajectory_selectors_cannot_join_structures(self, feff_code, two_structures, key):
        with pytest.raises(ValueError, match="apply to a 'trajectory' only"):
            build(
                feff_code,
                structures=two_structures,
                overrides={key: [0] if key == "step_ids" else 2},
            )

    def test_neither_source(self, feff_code):
        with pytest.raises(ValueError, match="exactly one of 'trajectory' or 'structures'"):
            build(feff_code)

    def test_both_sources(self, feff_code, trajectory, two_structures):
        with pytest.raises(ValueError, match="exactly one of 'trajectory' or 'structures'"):
            build(feff_code, trajectory=trajectory, structures=two_structures)

    @pytest.mark.parametrize("empty", [[], {}])
    def test_empty_structures(self, feff_code, empty):
        with pytest.raises(ValueError, match="at least one StructureData"):
            build(feff_code, structures=empty)
