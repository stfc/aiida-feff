"""Exit-code interpretation and node diagnosis for aiida-feff processes.

Each process class owns the guidance for its own declared exit codes via its
``EXIT_CODE_GUIDANCE`` mapping, placed next to ``spec.exit_code(...)``. That
avoids a separate string-keyed lookup table and makes collisions like exit 301
(``ERROR_PARTIAL_FAILURE`` on :class:`EnsembleExafsWorkChain` vs
``ERROR_ALL_RUNS_FAILED`` on :class:`FeffBatchCalculation`) impossible by
construction.

Inherited ``aiida-core`` scheduler codes (100, 110, 120, 131, 140, 150, 160)
have targeted advice here; any other inherited ``aiida-core`` code falls back
to the spec's own message so ``aiida-core`` upgrades never break the table.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from aiida import orm
from aiida.common.links import LinkType
from aiida.engine import CalcJob, Process, ProcessState

from aiida_feff._json import to_json_dict

#: Shared memory guidance referenced by both pre-flight notes and SIGKILL hints.
RAM_GUIDANCE_NOTE = (
    "Ensemble runs need roughly 4 GB of RAM; below that the OS can kill the "
    "AiiDA daemon (exit 137)."
)

_KILLED_EXIT = 137


@dataclass(frozen=True)
class ExitCodeGuidance:
    """Process-owned explanation for one exit code.

    Attributes:
        cause: Plain-language cause of the failure.
        remedy: Actionable next step for the caller.
        outputs_usable: True only when the process still registers its usual
            outputs and those outputs form a valid result.
    """

    cause: str
    remedy: str
    outputs_usable: bool = False


@dataclass(frozen=True)
class ChildFailure:
    """Summary of one failed child process attached to a parent diagnosis."""

    pk: int | None
    process_label: str
    exit_status: int | None
    name: str | None
    message: str | None
    cause: str | None
    remedy: str | None

    def to_dict(self) -> dict[str, Any]:
        """Return a strict JSON-serialisable dictionary."""
        return to_json_dict(self)


@dataclass(frozen=True)
class ExitDiagnosis:
    """Structured interpretation of a process exit status."""

    process_label: str
    exit_status: int
    name: str
    message: str
    cause: str
    remedy: str
    outputs_usable: bool
    child_failures: tuple[ChildFailure, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a strict JSON-serialisable dictionary."""
        return to_json_dict(self)


# Targeted advice for common aiida-core CalcJob / scheduler exit codes.
_SCHEDULER_GUIDANCE: dict[int, ExitCodeGuidance] = {
    100: ExitCodeGuidance(
        cause="The calcjob finished without a retrieved folder, so nothing can be parsed.",
        remedy="Check the transport and scheduler logs on the computer, then resubmit.",
    ),
    110: ExitCodeGuidance(
        cause="The scheduler killed the job for exceeding its memory request.",
        remedy=(
            "Raise the memory request in options. For batch jobs, a lower n_workers "
            "runs fewer FEFF instances at once and needs less memory."
        ),
    ),
    120: ExitCodeGuidance(
        cause="The scheduler killed the job at max_wallclock_seconds.",
        remedy=(
            "Raise max_wallclock_seconds in options. For batch jobs, a smaller "
            "batch_size gives each chunk less work."
        ),
    ),
    131: ExitCodeGuidance(
        cause="The scheduler rejected the account in options.",
        remedy="Correct the account in options and resubmit.",
    ),
    140: ExitCodeGuidance(
        cause="The compute node running the job failed.",
        remedy="Resubmit; the failure is on the cluster, not in the inputs.",
    ),
    150: ExitCodeGuidance(
        cause="A process monitor stopped the job. The message says which monitor.",
        remedy="Check the monitor configuration, then resubmit if it was a false positive.",
    ),
    160: ExitCodeGuidance(
        cause="Copying files to the stash location failed.",
        remedy="Check the stash path and its permissions on the computer.",
    ),
}


def known_processes() -> tuple[type[Process], ...]:
    """Return the aiida-feff process classes registered for exit-code lookup."""
    from aiida_feff.calculations.feff import FeffCalculation
    from aiida_feff.calculations.feff_batch import FeffBatchCalculation
    from aiida_feff.workflows.chir import ChirWorkChain
    from aiida_feff.workflows.comparison import ExafsComparisonWorkChain
    from aiida_feff.workflows.ensemble import EnsembleExafsWorkChain
    from aiida_feff.workflows.fit_static import StaticFitWorkChain

    return (
        EnsembleExafsWorkChain,
        ChirWorkChain,
        ExafsComparisonWorkChain,
        StaticFitWorkChain,
        FeffCalculation,
        FeffBatchCalculation,
    )


def _resolve_process_class(process: type[Process] | str) -> type[Process] | None:
    if isinstance(process, type) and issubclass(process, Process):
        return process
    if isinstance(process, str):
        for cls in known_processes():
            if cls.__name__ == process:
                return cls
    return None


def _process_label(process: type[Process] | str) -> str:
    if isinstance(process, type):
        return process.__name__
    return str(process)


def _spec_exit_code(process_cls: type[Process], exit_status: int) -> tuple[str, Any] | None:
    for name, code in process_cls.spec().exit_codes.items():
        if code.status == exit_status:
            return name, code
    return None


def describe_exit(process: type[Process] | str, exit_status: int) -> ExitDiagnosis | None:
    """Return the diagnosis for *exit_status* on *process*, or ``None`` if unknown.

    *process* may be a :class:`~aiida.engine.Process` subclass or its class
    name (``process_label``). Exit status ``0`` is success and returns ``None``.
    """
    if exit_status == 0:
        return None
    process_cls = _resolve_process_class(process)
    if process_cls is None:
        return None
    found = _spec_exit_code(process_cls, exit_status)
    if found is None:
        return None

    name, code = found
    own_guidance: Mapping[int, ExitCodeGuidance] = getattr(process_cls, "EXIT_CODE_GUIDANCE", {})
    guidance = own_guidance.get(exit_status)
    if guidance is None and issubclass(process_cls, CalcJob):
        guidance = _SCHEDULER_GUIDANCE.get(exit_status)
    if guidance is None:
        guidance = ExitCodeGuidance(
            cause=code.message or f"Process exited with status {exit_status} ({name}).",
            remedy="Read the process report for details.",
            outputs_usable=False,
        )

    return ExitDiagnosis(
        process_label=process_cls.__name__,
        exit_status=exit_status,
        name=name,
        message=code.message,
        cause=guidance.cause,
        remedy=guidance.remedy,
        outputs_usable=guidance.outputs_usable,
    )


def describe_killed(process: type[Process] | str) -> ExitDiagnosis:
    """Return the diagnosis for a local process killed by the OS (SIGKILL, 137)."""
    return ExitDiagnosis(
        process_label=_process_label(process),
        exit_status=_KILLED_EXIT,
        name="",
        message="",
        cause=(
            "The machine running the AiiDA daemon ran out of memory, and the OS killed "
            "the process (status 137)."
        ),
        remedy=(
            "Run the daemon on a host with at least 4 GB of RAM for ensemble runs, then resubmit."
        ),
        outputs_usable=False,
    )


def _node_process_class(node: orm.ProcessNode) -> type[Process] | None:
    try:
        cls = node.process_class
    except Exception:  # noqa: BLE001 - unregistered or synthetic node in tests
        return _resolve_process_class(node.process_label or "")
    if isinstance(cls, type) and issubclass(cls, Process):
        return cls
    return _resolve_process_class(node.process_label or "")


def _failed_children(node: orm.ProcessNode, max_children: int) -> tuple[ChildFailure, ...]:
    """Collect concise failure summaries for failed direct child processes."""
    if max_children <= 0:
        return ()
    links = node.base.links.get_outgoing(link_type=(LinkType.CALL_CALC, LinkType.CALL_WORK)).all()
    failures: list[ChildFailure] = []
    for link in links:
        child = link.node
        if not isinstance(child, orm.ProcessNode) or child.is_finished_ok:
            continue
        if child.process_state in (
            ProcessState.CREATED,
            ProcessState.RUNNING,
            ProcessState.WAITING,
        ):
            continue
        child_diag = diagnose(child, max_children=0)
        failures.append(
            ChildFailure(
                pk=child.pk,
                process_label=child.process_label or type(child).__name__,
                exit_status=child.exit_status,
                name=child_diag.name if child_diag is not None else None,
                message=child.exit_message or (child_diag.message if child_diag else None),
                cause=child_diag.cause if child_diag is not None else None,
                remedy=child_diag.remedy if child_diag is not None else None,
            )
        )
        if len(failures) >= max_children:
            break
    return tuple(failures)


def diagnose(node: orm.ProcessNode, *, max_children: int = 5) -> ExitDiagnosis | None:
    """Diagnose a failed or killed :class:`~aiida.orm.ProcessNode`.

    Returns ``None`` when the node succeeded or has not terminated with an exit
    status or kill state. For failed workchains, attaches up to *max_children*
    failed direct child summaries so the root cause is immediately visible.
    """
    label = node.process_label or type(node).__name__
    exit_status = node.exit_status

    if exit_status is None:
        if node.process_state is ProcessState.KILLED:
            return describe_killed(label)
        return None
    if exit_status == 0:
        return None

    base: ExitDiagnosis | None
    if exit_status == _KILLED_EXIT:
        base = describe_killed(label)
    else:
        process_cls = _node_process_class(node)
        base = describe_exit(process_cls if process_cls is not None else label, exit_status)
        if base is None:
            return None

    message = node.exit_message if node.exit_message else base.message
    children = _failed_children(node, max_children)
    return ExitDiagnosis(
        process_label=base.process_label,
        exit_status=base.exit_status,
        name=base.name,
        message=message,
        cause=base.cause,
        remedy=base.remedy,
        outputs_usable=base.outputs_usable,
        child_failures=children,
    )


__all__ = [
    "ChildFailure",
    "ExitCodeGuidance",
    "ExitDiagnosis",
    "RAM_GUIDANCE_NOTE",
    "describe_exit",
    "describe_killed",
    "diagnose",
    "known_processes",
]
