"""Tests for :mod:`aiida_feff.summary`.

Most cases wrap a *real* merged ``ExafsArchiveData`` in a hand-built workchain
node; ``TestRealWorkchainRuns`` runs the workchain in-process against the FEFF stand-in.
"""

from __future__ import annotations

import json
import stat
from pathlib import Path

import numpy as np
import pytest
from aiida import orm
from aiida.common.links import LinkType
from aiida.engine import ProcessState
from md_exafs.execution import DEFAULT_K_GRID
from md_exafs.hdf5 import BatchShardWriter

from aiida_feff.summary import (
    FIRST_SHELL_R_WINDOW,
    SCHEMA_VERSION,
    TASK_ID,
    derive_status,
    summarise,
)
from aiida_feff.workflows.ensemble import EnsembleExafsWorkChain
from tests.test_ensemble_run import (
    FAKE_FEFF,
    feff_rejecting_short_bonds,
    run_workchain,
    trajectory_with_bad_frames,
)

K = DEFAULT_K_GRID
R0 = 2.4
UNITS = {
    "chir_first_peak_amplitude": "Å^-3",
    "chir_first_peak_r_uncorrected": "Å",
    "k_min": "Å^-1",
    "ft_kweight": "dimensionless",
    "n_snapshots": "count",
}
PARTIAL_MESSAGE = "2 of 6 snapshot calculations failed."


def _chi(r: float = R0, *, k_stop: float | None = None) -> np.ndarray:
    chi = 0.1 * np.sin(2 * K * r) * np.exp(-0.05 * K**2)
    if k_stop is not None:
        chi = np.where(np.less_equal(K, k_stop), chi, np.nan)
    return chi


def full_ensemble_tasks() -> list[tuple[int, int, np.ndarray]]:
    """Three frames on two sites, every spectrum covering the whole k grid."""
    return [(f, s, _chi(R0 + 0.02 * f)) for f in range(3) for s in range(2)]


def merged_archive(tmp_path, tasks):
    """Write one shard from ``(frame, site, chi)`` tasks and merge it into an archive."""
    from aiida_feff.calcfunctions.archive import merge_exafs_shards
    from aiida_feff.data.archive import ExafsArchiveData

    path = tmp_path / "shard.h5"
    with BatchShardWriter(path, k_grid=K) as writer:
        for frame, site, chi in tasks:
            writer.add_task_result(frame, site, "Fe", chi)
    shard = ExafsArchiveData(file=str(path)).store()
    return merge_exafs_shards(shard_0=shard)


def archive_without_kweight(tmp_path, archive):
    """A copy of ``archive`` whose recorded Fourier parameters omit ``kweight``."""
    from aiida_feff.data.archive import ExafsArchiveData

    copy = tmp_path / "no_kweight.h5"
    with archive.as_path() as src:
        copy.write_bytes(Path(src).read_bytes())
    node = ExafsArchiveData(file=str(copy))
    node.base.attributes.set("fourier_params", {"kmin": 3.0, "kmax": 15.0})
    return node.store()


def three_frame_trajectory() -> orm.TrajectoryData:
    positions = np.zeros((3, 2, 3))
    positions[:, 1] = 1.435
    traj = orm.TrajectoryData()
    traj.set_array("positions", positions)
    traj.set_array("cells", np.tile(np.eye(3) * 2.87, (3, 1, 1)))
    traj.set_array("steps", np.arange(3))
    traj.base.attributes.set("symbols", ["Fe", "Fe"])
    return traj.store()


def workchain_node(
    archive=None,
    *,
    label="EnsembleExafsWorkChain",
    state=ProcessState.FINISHED,
    exit_status=0,
    exit_message=None,
    n_failed=0,
    with_inputs=True,
):
    """A stored workchain node carrying ``archive`` and ``n_failed`` as RETURN outputs."""
    from aiida_feff.data.parameters import FeffParameters

    node = orm.WorkChainNode()
    node.set_process_label(label)
    node.set_process_state(state)
    if exit_status is not None:
        node.set_exit_status(exit_status)
    if exit_message is not None:
        node.set_exit_message(exit_message)
    if with_inputs:
        params = FeffParameters(dict={"edge": "K", "radius": 4.0, "absorbing_atoms": "Fe"}).store()
        for name, value in {"parameters": params, "trajectory": three_frame_trajectory()}.items():
            node.base.links.add_incoming(value, LinkType.INPUT_WORK, name)
    node.store()

    if n_failed is not None:
        orm.Int(n_failed).store().base.links.add_incoming(node, LinkType.RETURN, "n_failed")
    if archive is not None:
        archive.base.links.add_incoming(node, LinkType.RETURN, "archive")
    return node


@pytest.fixture()
def ensemble_node(tmp_path, aiida_profile_clean):
    """A finished ensemble: 6 snapshots, 3 frames, 2 sites, full k coverage."""
    return workchain_node(merged_archive(tmp_path, full_ensemble_tasks()))


@pytest.mark.usefixtures("aiida_profile_clean")
class TestDeriveStatus:
    @pytest.mark.parametrize(
        ("state", "exit_status", "paused", "expected"),
        [
            (None, None, False, "created"),
            (ProcessState.CREATED, None, False, "created"),
            (ProcessState.WAITING, None, False, "waiting"),
            (ProcessState.RUNNING, None, False, "running"),
            (ProcessState.EXCEPTED, None, False, "excepted"),
            (ProcessState.KILLED, None, False, "killed"),
            (ProcessState.WAITING, None, True, "needs_attention"),
            (ProcessState.RUNNING, None, True, "needs_attention"),
            (ProcessState.FINISHED, 0, False, "finished"),
            (ProcessState.FINISHED, 1, False, "failed"),
            (ProcessState.FINISHED, 300, False, "failed"),
            (ProcessState.FINISHED, 301, False, "failed"),
        ],
    )
    def test_status(self, state, exit_status, paused, expected):
        node = orm.WorkChainNode()
        if state is not None:
            node.set_process_state(state)
        if exit_status is not None:
            node.set_exit_status(exit_status)
        if paused:
            node.pause()

        assert derive_status(node) == expected


@pytest.mark.usefixtures("aiida_profile_clean")
class TestInputValidation:
    def test_rejects_other_process_nodes(self):
        node = workchain_node(label="FeffCalculation", with_inputs=False, n_failed=None)

        with pytest.raises(ValueError, match="only supports EnsembleExafsWorkChain"):
            summarise(node)

    @pytest.mark.parametrize(
        "window", [(3.0, 1.0), (2.0, 2.0), (float("nan"), 3.0), (1.0, float("inf"))]
    )
    def test_rejects_an_invalid_first_shell_window(self, window):
        node = workchain_node(with_inputs=False, n_failed=None)

        with pytest.raises(ValueError, match="first_shell_window"):
            summarise(node, first_shell_window=window)


class TestFinishedEnsemble:
    def test_results_units_flags_and_first_shell_peak(self, ensemble_node):
        summary = summarise(ensemble_node)
        archive = ensemble_node.outputs.archive

        assert (summary.pk, summary.uuid) == (ensemble_node.pk, ensemble_node.uuid)
        assert (summary.status, summary.partial, summary.exit_code) == ("finished", False, 0)
        assert summary.diagnosis is None
        assert summary.warnings == ()
        assert summary.flags == {
            "all_snapshots_finished": True,
            "k_coverage_full": True,
            "ft_window_covered": True,
            "archive_present": True,
        }

        results = summary.results
        assert {
            key: results[key] for key in ("n_snapshots", "n_frames", "n_sites", "n_failed")
        } == {
            "n_snapshots": 6,
            "n_frames": 3,
            "n_sites": 2,
            "n_failed": 0,
        }
        assert results["k_min"] == pytest.approx(K[0])
        assert results["k_max"] == pytest.approx(K[-1])
        assert results["k_full_coverage_max"] == pytest.approx(K[-1])
        assert results["n_contributors_min"] == 6
        assert (results["ft_kmin"], results["ft_kmax"], results["ft_kweight"]) == (3.0, 15.0, 2)

        lo, hi = FIRST_SHELL_R_WINDOW
        in_window = (archive.r >= lo) & (archive.r <= hi)
        assert results["chir_first_peak_window"] == [lo, hi]
        assert results["chir_first_peak_amplitude"] == pytest.approx(
            archive.chir_mag[in_window].max()
        )
        assert results["chir_first_peak_r_uncorrected"] == pytest.approx(
            archive.r[in_window][np.argmax(archive.chir_mag[in_window])]
        )
        # sin(2kR) transforms to a peak at R; the three frames sit within 0.04 Å of R0.
        assert results["chir_first_peak_r_uncorrected"] == pytest.approx(R0, abs=0.1)

        assert {k: summary.units[k] for k in UNITS} == UNITS

    def test_inputs_are_read_without_building_structures(self, ensemble_node, monkeypatch):
        def refuse(*args, **kwargs):
            raise AssertionError("summarise() must not build StructureData from the trajectory")

        monkeypatch.setattr(orm.TrajectoryData, "get_step_structure", refuse)
        monkeypatch.setattr(orm.TrajectoryData, "get_structure", refuse, raising=False)

        port = EnsembleExafsWorkChain.spec().inputs["path_cw_threshold"]
        default = port.default() if callable(port.default) else port.default

        assert summarise(ensemble_node).inputs == {
            "edge": "K",
            "radius": 4.0,
            "absorbers": "Fe",
            "n_frames": 3,
            "n_sites": 2,
            "execution_mode": "serial",
            "path_cw_threshold": float(default.value),
        }

    def test_artifacts_and_lineage(self, ensemble_node):
        archive = ensemble_node.outputs.archive
        chir = orm.ArrayData()
        chir.set_array("r", np.arange(3.0))
        chir.store().base.links.add_incoming(ensemble_node, LinkType.RETURN, "chir")

        summary = summarise(ensemble_node)

        assert summary.to_dict()["artifacts"] == {
            "archive": {"uuid": archive.uuid, "type": "ExafsArchiveData"},
            "averaged_xas": {},
            "chir": {"uuid": chir.uuid, "type": "ArrayData"},
        }
        input_uuids = {
            link.node.uuid
            for link in ensemble_node.base.links.get_incoming(link_type=LinkType.INPUT_WORK)
        }
        assert len(input_uuids) == 2
        assert summary.parent_uuids == tuple(sorted(input_uuids))


class TestFirstShellWindow:
    def test_none_omits_the_heuristic(self, ensemble_node):
        summary = summarise(ensemble_node, first_shell_window=None)

        assert not [k for k in summary.results if k.startswith("chir_first_peak")]
        assert not [k for k in summary.units if k.startswith("chir_first_peak")]
        assert summary.results["n_snapshots"] == 6

    def test_custom_and_out_of_range_windows(self, ensemble_node):
        default = summarise(ensemble_node).results["chir_first_peak_amplitude"]

        custom = summarise(ensemble_node, first_shell_window=(1.5, 2.0))
        assert custom.results["chir_first_peak_window"] == [1.5, 2.0]
        assert 1.5 <= custom.results["chir_first_peak_r_uncorrected"] <= 2.0
        assert custom.results["chir_first_peak_amplitude"] < default

        beyond = summarise(ensemble_node, first_shell_window=(50.0, 60.0))
        assert beyond.results["chir_first_peak_window"] == [50.0, 60.0]
        assert beyond.results["chir_first_peak_r_uncorrected"] is None
        assert beyond.results["chir_first_peak_amplitude"] is None
        assert "chir_first_peak_r_uncorrected" not in beyond.units
        assert "chir_first_peak_amplitude" not in beyond.units


@pytest.mark.usefixtures("aiida_profile_clean")
class TestCoverage:
    @pytest.mark.parametrize(
        ("k_stops", "k_full_max", "n_min", "ft_covered"),
        [
            # The longer snapshot still backs every k, so the FT window keeps its data.
            ((None, 14.0), 14.0, 1, True),
            ((10.0, 10.0), 10.0, 0, False),
        ],
        ids=["one-short-snapshot", "ft-window-uncovered"],
    )
    def test_non_uniform_coverage(self, tmp_path, k_stops, k_full_max, n_min, ft_covered):
        tasks = [(i, 0, _chi(R0 + 0.02 * i, k_stop=stop)) for i, stop in enumerate(k_stops)]

        summary = summarise(workchain_node(merged_archive(tmp_path, tasks)))

        assert summary.results["k_full_coverage_max"] == pytest.approx(k_full_max)
        assert summary.results["n_contributors_min"] == n_min
        assert summary.flags["k_coverage_full"] is False
        assert summary.flags["ft_window_covered"] is ft_covered
        assert any("coverage is not uniform" in w for w in summary.warnings)
        assert any("Fourier-transform window" in w for w in summary.warnings) is not ft_covered

    def test_zero_contributors_everywhere_is_not_full_coverage(self, tmp_path):
        node = workchain_node(merged_archive(tmp_path, [(0, 0, np.full_like(K, np.nan))]))

        summary = summarise(node)

        assert summary.flags["k_coverage_full"] is False
        assert summary.flags["ft_window_covered"] is False
        assert summary.results["n_contributors_min"] == 0
        assert summary.results["k_full_coverage_max"] is None
        assert any("coverage is not uniform" in w for w in summary.warnings)
        # NaN-derived values must never reach a JSON payload.
        json.dumps(summary.to_dict(), allow_nan=False)
        json.dumps(summary.to_envelope(), allow_nan=False)

    def test_archive_without_kweight_omits_the_amplitude_unit(self, tmp_path):
        archive = merged_archive(tmp_path, full_ensemble_tasks())

        summary = summarise(workchain_node(archive_without_kweight(tmp_path, archive)))

        assert summary.results["ft_kweight"] is None
        assert summary.results["chir_first_peak_amplitude"] is not None
        assert "chir_first_peak_amplitude" not in summary.units
        assert "ft_kweight" not in summary.units
        assert summary.units["chir_first_peak_r_uncorrected"] == "Å"
        assert any("kweight" in w for w in summary.warnings)


@pytest.mark.usefixtures("aiida_profile_clean")
class TestFailedWorkchains:
    def test_partial_failure_keeps_the_surviving_results(self, tmp_path):
        archive = merged_archive(tmp_path, full_ensemble_tasks()[:4])
        node = workchain_node(archive, exit_status=301, exit_message=PARTIAL_MESSAGE, n_failed=2)

        summary = summarise(node)

        assert (summary.status, summary.partial, summary.exit_code) == ("failed", True, 301)
        assert summary.exit_message == PARTIAL_MESSAGE
        assert summary.diagnosis.outputs_usable is True
        assert (summary.results["n_snapshots"], summary.results["n_failed"]) == (4, 2)
        assert summary.flags["all_snapshots_finished"] is False
        assert summary.flags["archive_present"] is True
        assert any("2 snapshot calculation(s) failed" in w for w in summary.warnings)

    def test_all_failed_has_a_diagnosis_and_no_results(self):
        node = workchain_node(exit_status=300, n_failed=6)
        for index in range(2):
            child = orm.CalcJobNode()
            child.set_process_label("FeffCalculation")
            child.set_process_state(ProcessState.FINISHED)
            child.set_exit_status(310)
            child.base.links.add_incoming(node, LinkType.CALL_CALC, f"snap_{index}")
            child.store()

        summary = summarise(node)

        assert (summary.status, summary.partial, summary.exit_code) == ("failed", False, 300)
        assert summary.flags == {
            "all_snapshots_finished": False,
            "k_coverage_full": None,
            "ft_window_covered": None,
            "archive_present": False,
        }
        assert summary.artifacts["archive"] is None
        # Everything but the failure count needs an archive.
        assert all(v is None for k, v in summary.results.items() if k != "n_failed")
        assert summary.results["n_failed"] == 6
        assert set(summary.units) == {"n_failed"}
        assert summary.diagnosis.name == "ERROR_ALL_FAILED"
        assert summary.diagnosis.outputs_usable is False
        assert summary.diagnosis.cause in summary.warnings
        assert [(c.exit_status, c.name) for c in summary.diagnosis.child_failures] == [
            (310, "ERROR_MISSING_CHIDAT")
        ] * 2

    @pytest.mark.parametrize(
        ("node_kwargs", "status", "diagnosed_exit", "warning"),
        [
            # 301 without an archive has nothing to keep, so it is not partial.
            ({"exit_status": 301, "n_failed": 2}, "failed", 301, None),
            ({"exit_status": 999, "n_failed": None}, "failed", None, "exit code 999"),
            ({"n_failed": 0}, "finished", None, "without an ensemble archive"),
            (
                {"state": ProcessState.KILLED, "exit_status": None, "n_failed": None},
                "killed",
                137,
                "status 137",
            ),
        ],
        ids=["301-no-archive", "undiagnosed-999", "finished-no-archive", "killed"],
    )
    def test_runs_without_an_archive(self, node_kwargs, status, diagnosed_exit, warning):
        summary = summarise(workchain_node(**node_kwargs))

        assert (summary.status, summary.partial) == (status, False)
        assert summary.flags["archive_present"] is False
        assert (summary.diagnosis and summary.diagnosis.exit_status) == (diagnosed_exit or None)
        assert warning is None or any(warning in w for w in summary.warnings)


class TestSerialisation:
    def test_to_dict_and_envelope_are_strict_json(self, ensemble_node):
        summary = summarise(ensemble_node)

        payload = summary.to_dict()
        envelope = summary.to_envelope()

        assert json.loads(json.dumps(payload, allow_nan=False)) == payload
        assert payload["status"] == "finished"
        assert payload["parent_uuids"] == list(summary.parent_uuids)

        assert json.loads(json.dumps(envelope, allow_nan=False)) == envelope
        assert envelope["schema_version"] == SCHEMA_VERSION == 1
        assert envelope["task_id"] == TASK_ID == "exafs.ensemble.v1"
        assert envelope["pk"] == ensemble_node.pk
        assert (envelope["status"], envelope["partial"]) == ("finished", False)
        assert envelope["lineage"] == {"parent_uuids": list(summary.parent_uuids)}
        assert envelope["exit"] == {
            "code": 0,
            "name": None,
            "message": None,
            "cause": None,
            "remedy": None,
            "child_failures": [],
        }
        assert envelope["results"] == payload["results"]
        assert envelope["units"] == summary.units
        assert envelope["artifacts"]["archive"]["type"] == "ExafsArchiveData"


@pytest.mark.usefixtures("aiida_profile_clean")
class TestRealWorkchainRuns:
    """The same contract on nodes produced by the workchain itself."""

    @staticmethod
    def _run(tmp_path, computer, *, trajectory, script=FAKE_FEFF, code=None, **parameters):
        from aiida_feff.data.parameters import FeffParameters

        if code is None:
            path = tmp_path / "feff.sh"
            path.write_text(script)
            path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
            code = orm.InstalledCode(
                label="feff", computer=computer, filepath_executable=str(path)
            ).store()
        params = FeffParameters(dict={"edge": "K", "radius": 4.0, **parameters})
        results, node = run_workchain(code=code, trajectory=trajectory, parameters=params)
        return code, results, node

    def test_finished_run(self, tmp_path, aiida_localhost):
        trajectory = trajectory_with_bad_frames([])
        code, results, node = self._run(
            tmp_path, aiida_localhost, trajectory=trajectory, absorbing_atoms="Fe"
        )
        assert node.is_finished_ok, node.exit_message

        summary = summarise(node)

        assert (summary.status, summary.partial) == ("finished", False)
        assert (summary.results["n_snapshots"], summary.results["n_failed"]) == (6, 0)
        assert (summary.results["n_frames"], summary.results["n_sites"]) == (3, 2)
        assert summary.results["chir_first_peak_r_uncorrected"] == pytest.approx(2.48, abs=0.1)
        assert summary.units["chir_first_peak_amplitude"] == "Å^-3"
        assert all(summary.flags.values())
        assert summary.inputs["execution_mode"] == "serial"
        assert summary.artifacts["archive"].uuid == results["archive"].uuid
        assert summary.artifacts["chir"].uuid == results["chir"].uuid
        assert set(summary.artifacts["averaged_xas"]) == {"all", "site_0000", "site_0001"}
        assert {code.uuid, trajectory.uuid} <= set(summary.parent_uuids)
        assert summary.warnings == ()
        json.dumps(summary.to_envelope(), allow_nan=False)

    def test_partial_failure(self, tmp_path, aiida_localhost):
        code = feff_rejecting_short_bonds(tmp_path, aiida_localhost, label="partial-feff")
        _, _, node = self._run(
            tmp_path,
            aiida_localhost,
            code=code,
            trajectory=trajectory_with_bad_frames([1]),
            absorbing_atom=0,
        )
        assert node.exit_status == EnsembleExafsWorkChain.exit_codes.ERROR_PARTIAL_FAILURE.status

        summary = summarise(node)

        assert (summary.status, summary.partial) == ("failed", True)
        assert (summary.results["n_snapshots"], summary.results["n_failed"]) == (2, 1)
        assert summary.flags["archive_present"] is True
        assert summary.diagnosis.outputs_usable is True
        assert summary.exit_message == node.exit_message
        envelope = summary.to_envelope()
        json.dumps(envelope, allow_nan=False)
        assert envelope["exit"]["code"] == 301

    def test_all_snapshots_failing(self, tmp_path, aiida_localhost):
        _, _, node = self._run(
            tmp_path,
            aiida_localhost,
            script="#!/bin/bash\nexit 1\n",
            trajectory=trajectory_with_bad_frames([]),
            absorbing_atom=0,
        )
        assert node.exit_status == EnsembleExafsWorkChain.exit_codes.ERROR_ALL_FAILED.status

        summary = summarise(node)

        assert (summary.status, summary.partial) == ("failed", False)
        assert summary.artifacts["archive"] is None
        assert (summary.results["n_snapshots"], summary.results["n_failed"]) == (None, 3)
        assert summary.diagnosis.name == "ERROR_ALL_FAILED"
        called = {child.pk for child in node.called}
        assert summary.diagnosis.child_failures
        for failure in summary.diagnosis.child_failures:
            assert failure.pk in called
            assert (failure.process_label, failure.exit_status > 0) == ("FeffCalculation", True)
            assert failure.cause
            assert failure.remedy
        json.dumps(summary.to_envelope(), allow_nan=False)
