"""Tests for the headless ``verdi data feff`` commands: protocols, summarise and diagnose."""

from __future__ import annotations

import json

import pytest
from aiida import orm
from aiida.common.links import LinkType
from aiida.engine import ProcessState, run_get_node
from click.testing import CliRunner

from aiida_feff.cli import cmd_feff
from aiida_feff.protocols import DEFAULT_PROTOCOL, PROTOCOLS
from aiida_feff.remediation import diagnose
from aiida_feff.summary import TASK_ID, summarise, summarise_comparison
from aiida_feff.workflows.comparison import ExafsComparisonWorkChain
from tests.test_comparison import R1, R2, K, make_archive, shell_chi, xas
from tests.test_summary import full_ensemble_tasks, merged_archive, workchain_node


@pytest.fixture()
def runner():
    return CliRunner()


@pytest.fixture()
def finished_node(tmp_path, aiida_profile_clean):
    return workchain_node(merged_archive(tmp_path, full_ensemble_tasks()))


@pytest.fixture()
def partial_node(tmp_path, aiida_profile_clean):
    return workchain_node(
        merged_archive(tmp_path, full_ensemble_tasks()[:4]),
        exit_status=301,
        exit_message="2 of 6 snapshot calculations failed.",
        n_failed=2,
    )


@pytest.fixture()
def all_failed_node(aiida_profile_clean):
    node = workchain_node(exit_status=300, n_failed=6)
    child = orm.CalcJobNode()
    child.set_process_label("FeffCalculation")
    child.set_process_state(ProcessState.FINISHED)
    child.set_exit_status(310)
    child.base.links.add_incoming(node, LinkType.CALL_CALC, "snap_0000_site_0000")
    child.store()
    return node


def _invoke(runner, *args):
    result = runner.invoke(cmd_feff, [str(a) for a in args])
    assert result.exit_code == 0, result.output
    return result.output


def test_protocols_table_marks_the_default(runner):
    output = _invoke(runner, "protocols")

    assert "Radius" in output
    assert all(name in output for name in PROTOCOLS)
    assert f"{DEFAULT_PROTOCOL}*" in output


def test_protocols_json(runner):
    payload = json.loads(_invoke(runner, "protocols", "--json"))

    assert payload["default"] == DEFAULT_PROTOCOL
    assert payload["protocols"] == [proto.to_dict() for proto in PROTOCOLS.values()]


class TestSummarise:
    def test_text_report(self, runner, finished_node):
        output = _invoke(runner, "summarise", finished_node.pk)

        assert f"EnsembleExafsWorkChain PK={finished_node.pk}  status=finished" in output
        assert "partial" not in output
        assert "Warning" not in output
        for expected in ("n_snapshots", "ft_kweight", "chir_first_peak_amplitude", "Å^-3"):
            assert expected in output

    def test_text_report_flags_a_partial_run(self, runner, partial_node):
        output = _invoke(runner, "summarise", partial_node.pk)

        assert "status=failed" in output
        assert "partial: True" in output
        assert "2 snapshot calculation(s) failed" in output

    def test_json(self, runner, finished_node):
        payload = json.loads(_invoke(runner, "summarise", finished_node.pk, "--json"))

        assert payload == summarise(finished_node).to_dict()
        assert "schema_version" not in payload

    def test_envelope(self, runner, finished_node):
        payload = json.loads(_invoke(runner, "summarise", finished_node.pk, "--envelope"))

        assert payload == summarise(finished_node).to_envelope()
        assert (payload["schema_version"], payload["task_id"]) == (1, TASK_ID)

    def test_rejects_other_process_nodes(self, runner, aiida_profile_clean):
        node = workchain_node(label="FeffCalculation", with_inputs=False, n_failed=None)

        result = runner.invoke(cmd_feff, ["summarise", str(node.pk)])

        assert result.exit_code != 0
        assert "only supports EnsembleExafsWorkChain" in result.output

    def test_comparison_node_json_and_no_envelope(self, runner, tmp_path, aiida_profile_clean):
        chis = {(f, s): shell_chi(r) for f in (0, 1) for s, r in enumerate((R1, R2))}
        archive = make_archive(tmp_path, chis)
        _, node = run_get_node(
            ExafsComparisonWorkChain, archive=archive, experiment=xas(K, archive.chi)
        )
        assert node.is_finished_ok, node.exit_message

        payload = json.loads(_invoke(runner, "summarise", node.pk, "--json"))
        result = runner.invoke(cmd_feff, ["summarise", str(node.pk), "--envelope"])

        assert payload == summarise_comparison(node).to_dict()
        assert payload["process_label"] == "ExafsComparisonWorkChain"
        assert result.exit_code != 0
        assert "--envelope is only supported for EnsembleExafsWorkChain" in result.output


class TestDiagnose:
    def test_clean_node_text(self, runner, finished_node):
        output = _invoke(runner, "diagnose", finished_node.pk)

        assert f"Process PK={finished_node.pk}" in output
        assert "has no failure diagnosis" in output

    def test_clean_node_json_is_null(self, runner, finished_node):
        assert json.loads(_invoke(runner, "diagnose", finished_node.pk, "--json")) is None

    def test_failed_node_text(self, runner, all_failed_node):
        output = _invoke(runner, "diagnose", all_failed_node.pk)

        diagnosis = diagnose(all_failed_node)
        child = diagnosis.child_failures[0]
        assert f"EnsembleExafsWorkChain PK={all_failed_node.pk}" in output
        assert "exit=300 (ERROR_ALL_FAILED)" in output
        assert "outputs_usable: False" in output
        assert diagnosis.cause in output
        assert diagnosis.remedy in output
        assert f"child PK={child.pk} (FeffCalculation) exit=310" in output

    def test_failed_node_json(self, runner, all_failed_node):
        payload = json.loads(_invoke(runner, "diagnose", all_failed_node.pk, "--json"))

        assert payload == diagnose(all_failed_node).to_dict()
        assert payload["child_failures"][0]["name"] == "ERROR_MISSING_CHIDAT"

    def test_rejects_a_node_that_is_not_a_process(self, runner, aiida_profile_clean):
        node = orm.Int(1).store()

        result = runner.invoke(cmd_feff, ["diagnose", str(node.pk)])

        assert result.exit_code != 0
        assert "not a ProcessNode" in result.output
