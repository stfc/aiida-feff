"""Tests for exit-code guidance and node diagnosis in :mod:`aiida_feff.remediation`."""

from __future__ import annotations

import json

import pytest
from aiida import orm
from aiida.common.links import LinkType
from aiida.engine import ProcessState

from aiida_feff.calculations.feff import FeffCalculation
from aiida_feff.calculations.feff_batch import FeffBatchCalculation
from aiida_feff.remediation import (
    ChildFailure,
    describe_exit,
    describe_killed,
    diagnose,
    known_processes,
)
from aiida_feff.workflows.chir import ChirWorkChain
from aiida_feff.workflows.comparison import ExafsComparisonWorkChain
from aiida_feff.workflows.ensemble import EnsembleExafsWorkChain
from aiida_feff.workflows.fit_static import StaticFitWorkChain

#: Codes below this are aiida-core's own (generic and scheduler).
PLUGIN_STATUS_FLOOR = 200

PROCESSES = known_processes()
WORKCHAIN_LABEL = "EnsembleExafsWorkChain"


def _spec_statuses(process) -> dict[int, str]:
    return {code.status: name for name, code in process.spec().exit_codes.items()}


def _plugin_statuses(process) -> set[int]:
    return {s for s in _spec_statuses(process) if s >= PLUGIN_STATUS_FLOOR}


def _guidance(process) -> dict:
    return getattr(process, "EXIT_CODE_GUIDANCE", {})


def test_known_processes():
    expected = (
        EnsembleExafsWorkChain,
        ChirWorkChain,
        ExafsComparisonWorkChain,
        StaticFitWorkChain,
        FeffCalculation,
        FeffBatchCalculation,
    )
    assert expected == PROCESSES


@pytest.mark.parametrize("process", PROCESSES, ids=lambda p: p.__name__)
class TestGuidanceTable:
    def test_every_plugin_exit_code_has_guidance(self, process):
        missing = _plugin_statuses(process) - set(_guidance(process))
        assert not missing, f"{process.__name__} lacks guidance for {sorted(missing)}"

    def test_guidance_refers_only_to_declared_exit_codes(self, process):
        stale = set(_guidance(process)) - set(_spec_statuses(process))
        assert not stale, f"{process.__name__} has guidance for undeclared {sorted(stale)}"

    def test_describe_exit_agrees_by_class_and_by_name(self, process):
        for status in sorted(_plugin_statuses(process)):
            diagnosis = describe_exit(process, status)
            assert diagnosis is not None
            assert diagnosis == describe_exit(process.__name__, status)

            code = next(c for c in process.spec().exit_codes.values() if c.status == status)
            guidance = process.EXIT_CODE_GUIDANCE[status]
            assert diagnosis.process_label == process.__name__
            assert diagnosis.exit_status == status
            assert diagnosis.message == code.message
            assert diagnosis.cause.strip()
            assert diagnosis.remedy.strip()
            assert diagnosis.cause == guidance.cause
            assert diagnosis.remedy == guidance.remedy
            assert diagnosis.outputs_usable == guidance.outputs_usable


def test_exit_301_means_different_things_per_process():
    partial = describe_exit(EnsembleExafsWorkChain, 301)
    all_failed = describe_exit(FeffBatchCalculation, 301)

    assert (partial.name, partial.outputs_usable) == ("ERROR_PARTIAL_FAILURE", True)
    assert (all_failed.name, all_failed.outputs_usable) == ("ERROR_ALL_RUNS_FAILED", False)


@pytest.mark.parametrize(
    ("process", "status"),
    [
        (EnsembleExafsWorkChain, 0),
        (EnsembleExafsWorkChain, 999),
        ("NoSuchProcess", 301),
        # 310 belongs to FeffCalculation; the workchain never declares it.
        (EnsembleExafsWorkChain, 310),
        # Calcjob scheduler advice must not leak onto a workchain.
        (EnsembleExafsWorkChain, 110),
    ],
)
def test_describe_exit_without_a_diagnosis(process, status):
    assert describe_exit(process, status) is None


@pytest.mark.parametrize("process", [FeffCalculation, FeffBatchCalculation])
@pytest.mark.parametrize(("status", "keyword"), [(110, "memory"), (120, "wallclock")])
def test_inherited_scheduler_codes_get_targeted_advice(process, status, keyword):
    diagnosis = describe_exit(process, status)

    assert diagnosis is not None
    assert keyword in (diagnosis.cause + diagnosis.remedy).lower()
    assert diagnosis.outputs_usable is False
    assert diagnosis.remedy != "Read the process report for details."


@pytest.mark.parametrize("process", [EnsembleExafsWorkChain, FeffCalculation])
@pytest.mark.parametrize("status", [1, 10])
def test_other_inherited_codes_fall_back_to_the_spec_message(process, status):
    diagnosis = describe_exit(process, status)

    assert diagnosis is not None
    assert diagnosis.exit_status == status
    assert diagnosis.cause.strip()
    assert diagnosis.remedy.strip()
    assert diagnosis.outputs_usable is False


def test_describe_killed():
    diagnosis = describe_killed(EnsembleExafsWorkChain)

    assert diagnosis.process_label == WORKCHAIN_LABEL
    assert diagnosis.exit_status == 137
    assert diagnosis.outputs_usable is False
    assert "4 GB" in diagnosis.remedy
    assert describe_killed("SomeLabel").process_label == "SomeLabel"


def _process_node(
    cls=orm.WorkChainNode,
    *,
    label=WORKCHAIN_LABEL,
    state=ProcessState.FINISHED,
    exit_status=None,
    exit_message=None,
    parent=None,
    link_label="child",
):
    node = cls()
    node.set_process_label(label)
    node.set_process_state(state)
    if exit_status is not None:
        node.set_exit_status(exit_status)
    if exit_message is not None:
        node.set_exit_message(exit_message)
    if parent is not None:
        node.base.links.add_incoming(parent, link_type=LinkType.CALL_CALC, link_label=link_label)
    return node.store()


def _feff_child(parent, label, **kwargs):
    return _process_node(
        orm.CalcJobNode, label="FeffCalculation", parent=parent, link_label=label, **kwargs
    )


@pytest.mark.usefixtures("aiida_profile_clean")
class TestDiagnose:
    @pytest.mark.parametrize(
        "node_kwargs",
        [
            {"exit_status": 0},
            {"exit_status": 999},
            {"state": ProcessState.CREATED},
            {"state": ProcessState.RUNNING},
        ],
        ids=["ok", "unknown-exit", "created", "running"],
    )
    def test_no_diagnosis(self, node_kwargs):
        assert diagnose(_process_node(**node_kwargs)) is None

    @pytest.mark.parametrize(
        "node_kwargs",
        [{"state": ProcessState.KILLED}, {"exit_status": 137}],
        ids=["killed-state", "exit-137"],
    )
    def test_killed_diagnosis(self, node_kwargs):
        assert diagnose(_process_node(**node_kwargs)) == describe_killed(WORKCHAIN_LABEL)

    @pytest.mark.parametrize(
        ("node_cls", "process", "status", "message", "name", "usable"),
        [
            (orm.WorkChainNode, EnsembleExafsWorkChain, 300, None, "ERROR_ALL_FAILED", False),
            (
                orm.WorkChainNode,
                EnsembleExafsWorkChain,
                301,
                "2 of 6 snapshot calculations failed.",
                "ERROR_PARTIAL_FAILURE",
                True,
            ),
            # Same status, resolved by the node's process label.
            (orm.CalcJobNode, FeffBatchCalculation, 301, None, "ERROR_ALL_RUNS_FAILED", False),
        ],
    )
    def test_failed_node_uses_process_guidance(
        self, node_cls, process, status, message, name, usable
    ):
        node = _process_node(
            node_cls, label=process.__name__, exit_status=status, exit_message=message
        )

        diagnosis = diagnose(node)

        assert (diagnosis.name, diagnosis.outputs_usable) == (name, usable)
        assert diagnosis.cause == process.EXIT_CODE_GUIDANCE[status].cause
        assert diagnosis.message == (message or describe_exit(process, status).message)
        assert diagnosis.child_failures == ()


@pytest.mark.usefixtures("aiida_profile_clean")
class TestDiagnoseChildFailures:
    def test_failed_children_carry_their_own_guidance_and_serialise_to_json(self):
        parent = _process_node(exit_status=300)
        chidat = _feff_child(parent, "a", exit_status=310, exit_message="FEFF wrote no chi.dat.")
        wallclock = _feff_child(parent, "b", exit_status=120)

        diagnosis = diagnose(parent)
        failures = {c.exit_status: c for c in diagnosis.child_failures}

        assert set(failures) == {310, 120}
        assert failures[310] == ChildFailure(
            pk=chidat.pk,
            process_label="FeffCalculation",
            exit_status=310,
            name="ERROR_MISSING_CHIDAT",
            message="FEFF wrote no chi.dat.",
            cause=FeffCalculation.EXIT_CODE_GUIDANCE[310].cause,
            remedy=FeffCalculation.EXIT_CODE_GUIDANCE[310].remedy,
        )
        assert failures[120].pk == wallclock.pk
        assert failures[120].name == "ERROR_SCHEDULER_OUT_OF_WALLTIME"
        assert "wallclock" in failures[120].cause.lower()

        payload = diagnosis.to_dict()
        assert json.loads(json.dumps(payload, allow_nan=False)) == payload
        assert payload["exit_status"] == 300
        assert {c["pk"]: c["message"] for c in payload["child_failures"]} == {
            chidat.pk: "FEFF wrote no chi.dat.",
            wallclock.pk: "The job ran out of walltime.",
        }

    def test_max_children_limits_and_ok_or_running_children_are_ignored(self):
        parent = _process_node(exit_status=300)
        _feff_child(parent, "a", exit_status=310)
        _feff_child(parent, "b", exit_status=310)
        _feff_child(parent, "ok", exit_status=0)
        _feff_child(parent, "running", state=ProcessState.RUNNING)

        assert len(diagnose(parent).child_failures) == 2
        assert len(diagnose(parent, max_children=1).child_failures) == 1
        assert diagnose(parent, max_children=0).child_failures == ()
