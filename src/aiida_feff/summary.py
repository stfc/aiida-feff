"""Domain summary and optional result envelope for :class:`EnsembleExafsWorkChain`.

:func:`summarise` returns a typed :class:`EnsembleSummary` dataclass computed
purely from stored outputs and the ensemble archive:

- Nothing is written or stored; the ensemble mean is read from the archive,
  never recomputed.
- ``status`` is derived from AiiDA process state on every call.
- Physics checks are tri-state ``flags`` (``True`` / ``False`` / ``None`` when
  unknowable); ``warnings`` restates conditions a human must not miss.
- ``to_dict()`` returns a strict JSON-serialisable dict; ``to_envelope()``
  wraps it in the provisional orchestrator envelope (``schema_version``,
  ``task_id``, ``lineage``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from aiida import orm
from aiida.common.links import LinkType
from aiida.engine import ProcessState

from aiida_feff._json import to_json_dict
from aiida_feff.data.archive import ExafsArchiveData
from aiida_feff.plan import resolve_absorber_indices, structure_symbols
from aiida_feff.remediation import ExitDiagnosis, diagnose
from aiida_feff.utils import sort_frame_labels, trajectory_frame_indices
from aiida_feff.workflows.ensemble import EnsembleExafsWorkChain, dynamic_outputs

SCHEMA_VERSION = 1
TASK_ID = "exafs.ensemble.v1"

#: Default R window (Å) searched for the phase-uncorrected first-shell peak.
#: Pass ``first_shell_window=None`` to :func:`summarise` to omit this heuristic,
#: or pass a custom ``(r_min, r_max)`` pair for unusually short or long shells.
FIRST_SHELL_R_WINDOW: tuple[float, float] = (1.0, 3.0)

_WORKCHAIN_LABEL = EnsembleExafsWorkChain.__name__
_PARTIAL_EXIT = EnsembleExafsWorkChain.exit_codes.ERROR_PARTIAL_FAILURE.status
_FAILURE_STATUSES = frozenset({"failed", "excepted", "killed"})


@dataclass(frozen=True)
class ArtifactRef:
    """Reference to a stored output node."""

    uuid: str
    type: str

    def to_dict(self) -> dict[str, str]:
        """Return a strict JSON-serialisable dictionary."""
        return {"uuid": self.uuid, "type": self.type}


@dataclass(frozen=True)
class EnsembleSummary:
    """Structured summary of an :class:`EnsembleExafsWorkChain` node."""

    pk: int | None
    uuid: str
    status: str
    partial: bool
    exit_code: int | None
    exit_message: str | None
    diagnosis: ExitDiagnosis | None
    results: dict[str, Any]
    units: dict[str, str]
    flags: dict[str, bool | None]
    inputs: dict[str, Any]
    artifacts: dict[str, Any]
    parent_uuids: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a strict JSON-serialisable dictionary of the domain summary."""
        return to_json_dict(self)

    def to_envelope(
        self, *, task_id: str = TASK_ID, schema_version: int = SCHEMA_VERSION
    ) -> dict[str, Any]:
        """Serialise into the provisional agent/orchestrator envelope format."""
        diag = self.diagnosis
        return to_json_dict(
            {
                "schema_version": schema_version,
                "task_id": task_id,
                "pk": self.pk,
                "uuid": self.uuid,
                "status": self.status,
                "exit": {
                    "code": self.exit_code,
                    "name": diag.name if diag is not None else None,
                    "message": self.exit_message
                    if self.exit_message is not None
                    else (diag.message if diag is not None else None),
                    "cause": diag.cause if diag is not None else None,
                    "remedy": diag.remedy if diag is not None else None,
                    "child_failures": diag.child_failures if diag is not None else (),
                },
                "partial": self.partial,
                "units": self.units,
                "results": self.results,
                "flags": self.flags,
                "inputs": self.inputs,
                "artifacts": self.artifacts,
                "lineage": {"parent_uuids": self.parent_uuids},
                "warnings": self.warnings,
            }
        )


def derive_status(node: orm.ProcessNode) -> str:
    """Return a normalised status string derived from *node*'s process state.

    ``failed`` (finished with nonzero exit) and ``excepted`` (engine error)
    stay distinct; a paused running/waiting node is ``needs_attention``.
    """
    state = node.process_state
    if state is None or state is ProcessState.CREATED:
        return "created"
    if state in (ProcessState.WAITING, ProcessState.RUNNING) and node.paused:
        return "needs_attention"
    if state is ProcessState.FINISHED:
        return "finished" if node.exit_status == 0 else "failed"
    return str(state.value)


@dataclass
class _ArchiveReadout:
    k: np.ndarray | None = None
    chi: np.ndarray | None = None
    counts: np.ndarray | None = None
    n_frames: int | None = None
    n_sites: int | None = None
    ft_kmin: float | None = None
    ft_kmax: float | None = None
    kweight: int | None = None
    chir_r: np.ndarray | None = None
    chir_mag: np.ndarray | None = None


def _read_archive(archive: ExafsArchiveData) -> _ArchiveReadout:
    with archive.reader() as reader:
        out = _ArchiveReadout(
            k=np.asarray(reader.k, dtype=float),
            chi=np.asarray(reader.chi, dtype=float),
            counts=_optional_array(reader.n_contributors),
            chir_r=_optional_array(reader.r),
            chir_mag=_optional_array(reader.chir_mag),
            n_frames=_count_unique(reader.frame_indices),
            n_sites=_count_unique(reader.site_indices),
        )
    recorded = archive.fourier_params
    if recorded is not None:
        out.ft_kmin = _finite(recorded.get("kmin"))
        out.ft_kmax = _finite(recorded.get("kmax"))
        kweight = recorded.get("kweight")
        out.kweight = int(kweight) if kweight is not None else None
    return out


def _first_shell_peak(
    r: np.ndarray | None,
    mag: np.ndarray | None,
    window: tuple[float, float] | None,
) -> tuple[float | None, float | None]:
    """Return the phase-uncorrected |chi(R)| maximum inside *window* (Å)."""
    if window is None or r is None or mag is None:
        return None, None
    lo, hi = window
    indices = np.flatnonzero((r >= lo) & (r <= hi) & np.isfinite(mag))
    if indices.size == 0:
        return None, None
    best = indices[int(np.argmax(mag[indices]))]
    return _finite(r[best]), _finite(mag[best])


def _results_and_units(
    readout: _ArchiveReadout,
    n_failed: int | None,
    first_shell_window: tuple[float, float] | None,
) -> tuple[dict[str, Any], dict[str, str]]:
    counts = readout.counts
    k = readout.k
    n_snapshots = int(counts.max()) if counts is not None and counts.size else None
    peak_r, peak_amp = _first_shell_peak(readout.chir_r, readout.chir_mag, first_shell_window)

    k_full_max = None
    if counts is not None and counts.size and n_snapshots is not None and n_snapshots > 0:
        full = counts == n_snapshots
        if full.any() and k is not None:
            k_full_max = _finite(k[full].max())

    results: dict[str, Any] = {
        "n_snapshots": n_snapshots,
        "n_frames": readout.n_frames,
        "n_sites": readout.n_sites,
        "n_failed": int(n_failed) if n_failed is not None else None,
        "k_min": _finite(k[0]) if k is not None and k.size else None,
        "k_max": _finite(k[-1]) if k is not None and k.size else None,
        "k_full_coverage_max": k_full_max,
        "n_contributors_min": int(counts.min()) if counts is not None and counts.size else None,
        "ft_kmin": readout.ft_kmin,
        "ft_kmax": readout.ft_kmax,
        "ft_kweight": readout.kweight,
    }
    if first_shell_window is not None:
        lo, hi = first_shell_window
        has_chir = readout.chir_r is not None and readout.chir_mag is not None
        results["chir_first_peak_window"] = [float(lo), float(hi)] if has_chir else None
        results["chir_first_peak_r_uncorrected"] = peak_r
        results["chir_first_peak_amplitude"] = peak_amp

    all_units: dict[str, str] = {
        "n_snapshots": "count",
        "n_frames": "count",
        "n_sites": "count",
        "n_failed": "count",
        "k_min": "Å^-1",
        "k_max": "Å^-1",
        "k_full_coverage_max": "Å^-1",
        "n_contributors_min": "count",
        "ft_kmin": "Å^-1",
        "ft_kmax": "Å^-1",
        "ft_kweight": "dimensionless",
        "chir_first_peak_window": "Å",
        "chir_first_peak_r_uncorrected": "Å",
    }
    if readout.kweight is not None:
        all_units["chir_first_peak_amplitude"] = f"Å^-{readout.kweight + 1}"

    units = {
        key: all_units[key] for key in results if key in all_units and results[key] is not None
    }
    return results, units


def _flags(
    readout: _ArchiveReadout, n_failed: int | None, archive_present: bool
) -> dict[str, bool | None]:
    ft_covered: bool | None = None
    if (
        readout.k is not None
        and readout.chi is not None
        and readout.ft_kmin is not None
        and readout.ft_kmax is not None
    ):
        window = (readout.k >= readout.ft_kmin) & (readout.k <= readout.ft_kmax)
        ft_covered = bool(window.any() and np.isfinite(readout.chi[window]).all())

    counts = readout.counts
    k_full: bool | None = None
    if counts is not None and counts.size:
        k_full = bool(counts[0] > 0 and np.all(counts == counts[0]))

    return {
        "all_snapshots_finished": None if n_failed is None else bool(n_failed == 0),
        "k_coverage_full": k_full,
        "ft_window_covered": ft_covered,
        "archive_present": archive_present,
    }


def _warnings(
    status: str,
    exit_code: int | None,
    diagnosis: ExitDiagnosis | None,
    readout: _ArchiveReadout,
    flags: dict[str, bool | None],
    n_failed: int | None,
    partial: bool,
) -> tuple[str, ...]:
    out: list[str] = []
    if partial:
        out.append(
            f"{n_failed} snapshot calculation(s) failed; the averages cover only the "
            "snapshots that finished."
        )
    elif status in _FAILURE_STATUSES:
        if diagnosis is not None:
            out.append(diagnosis.cause)
        else:
            code_text = f" with exit code {exit_code}" if exit_code is not None else ""
            out.append(f"The workchain ended as {status}{code_text}.")
    if flags["archive_present"] is False and status == "finished":
        out.append("The workchain finished without an ensemble archive; there are no results.")
    if flags["k_coverage_full"] is False and readout.counts is not None:
        out.append(
            f"χ(k) coverage is not uniform: contributors range from "
            f"{int(readout.counts.min())} to {int(readout.counts.max())} across the k grid."
        )
    if flags["ft_window_covered"] is False:
        out.append(
            f"The Fourier-transform window [{readout.ft_kmin}, {readout.ft_kmax}] Å^-1 is "
            "not fully covered by χ(k); |χ(R)| is damped there."
        )
    if readout.chi is not None and readout.kweight is None:
        out.append("The archive does not record kweight, so the |χ(R)| amplitude unit is omitted.")
    return tuple(out)


def _input_value(node: orm.ProcessNode, name: str) -> Any:
    if name in node.inputs:
        return node.inputs[name].value
    port: Any = EnsembleExafsWorkChain.spec().inputs[name]
    default = port.default() if callable(port.default) else port.default
    return default.value if default is not None else None


def _requested_frames_and_symbols(
    node: orm.ProcessNode,
) -> tuple[int | None, list[str] | None]:
    """Read frame count and reference-frame symbols without building StructureData/pymatgen."""
    if "structures" in node.inputs:
        labels = sort_frame_labels(node.inputs.structures.keys())
        if not labels:
            return 0, None
        return len(labels), structure_symbols(node.inputs.structures[labels[-1]])
    if "trajectory" in node.inputs:
        traj = node.inputs.trajectory
        step_ids = node.inputs.step_ids.get_list() if "step_ids" in node.inputs else None
        interval = int(_input_value(node, "sample_interval"))
        try:
            indices = trajectory_frame_indices(traj, step_ids, interval)
        except ValueError:
            indices = None
        raw_symbols = traj.base.attributes.get("symbols", None)
        symbols = list(raw_symbols) if raw_symbols is not None else None
        return (None if indices is None else len(indices)), symbols
    return None, None


def _inputs_summary(node: orm.ProcessNode) -> dict[str, Any]:
    params = node.inputs.parameters.get_dict() if "parameters" in node.inputs else {}
    n_frames, symbols = _requested_frames_and_symbols(node)

    n_sites: int | None
    spec = params.get("absorbing_atoms")
    if spec is None:
        n_sites = 1
    elif symbols is None:
        n_sites = None
    else:
        try:
            n_sites = len(resolve_absorber_indices(symbols, spec))
        except (ValueError, TypeError):
            n_sites = None

    return {
        "edge": params.get("edge"),
        "radius": _finite(params.get("radius")),
        "absorbers": params.get("absorbing_atoms", params.get("absorbing_atom", 0)),
        "n_frames": n_frames,
        "n_sites": n_sites,
        "execution_mode": "batch" if "batch_size" in node.inputs else "serial",
        "path_cw_threshold": _finite(_input_value(node, "path_cw_threshold")),
    }


def _artifacts(
    archive: ExafsArchiveData | None,
    averaged: dict[str, Any],
    paths: Any,
    chir: Any,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "archive": _ref(archive) if archive is not None else None,
        "averaged_xas": {key: _ref(n) for key, n in sorted(averaged.items())},
    }
    if chir is not None:
        out["chir"] = _ref(chir)
    if paths is not None:
        out["path_contributions"] = _ref(paths)
    return out


def _ref(node: orm.Node) -> ArtifactRef:
    return ArtifactRef(uuid=node.uuid, type=type(node).__name__)


def _parent_uuids(node: orm.ProcessNode) -> tuple[str, ...]:
    links = node.base.links.get_incoming(link_type=LinkType.INPUT_WORK).all()
    return tuple(sorted(link.node.uuid for link in links))


def summarise(
    node: orm.ProcessNode,
    *,
    first_shell_window: tuple[float, float] | None = FIRST_SHELL_R_WINDOW,
) -> EnsembleSummary:
    """Return the structured summary for an :class:`EnsembleExafsWorkChain` node.

    Raises:
        ValueError: If *node* is not an :class:`EnsembleExafsWorkChain` node, or
            if *first_shell_window* is invalid.
    """
    if node.process_label != _WORKCHAIN_LABEL:
        raise ValueError(
            f"summarise() only supports {_WORKCHAIN_LABEL} nodes; "
            f"node {node.pk} is {node.process_label!r}."
        )
    if first_shell_window is not None:
        lo, hi = first_shell_window
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ValueError(
                f"first_shell_window must be finite (lo < hi); got {first_shell_window}"
            )

    status = derive_status(node)
    exit_code = node.exit_status
    diagnosis = diagnose(node)
    archive = node.outputs.archive if "archive" in node.outputs else None
    averaged = dynamic_outputs(node, "averaged_xas")
    paths = node.outputs.path_contributions if "path_contributions" in node.outputs else None
    chir = node.outputs.chir if "chir" in node.outputs else None
    n_failed = node.outputs.n_failed.value if "n_failed" in node.outputs else None
    partial = bool(status == "failed" and exit_code == _PARTIAL_EXIT and archive is not None)

    readout = _read_archive(archive) if archive is not None else _ArchiveReadout()
    results, units = _results_and_units(readout, n_failed, first_shell_window)
    flags = _flags(readout, n_failed, archive_present=archive is not None)
    warnings = _warnings(status, exit_code, diagnosis, readout, flags, n_failed, partial)

    return EnsembleSummary(
        pk=node.pk,
        uuid=node.uuid,
        status=status,
        partial=partial,
        exit_code=exit_code,
        exit_message=node.exit_message,
        diagnosis=diagnosis,
        results=results,
        units=units,
        flags=flags,
        inputs=_inputs_summary(node),
        artifacts=_artifacts(archive, averaged, paths, chir),
        parent_uuids=_parent_uuids(node),
        warnings=warnings,
    )


_COMPARISON_LABELS = frozenset({"ExafsComparisonWorkChain", "StaticFitWorkChain"})


@dataclass(frozen=True)
class ComparisonSummary:
    """Compact summary of an :class:`ExafsComparisonWorkChain` or :class:`StaticFitWorkChain`."""

    pk: int | None
    uuid: str
    process_label: str
    status: str
    exit_code: int | None
    exit_message: str | None
    diagnosis: ExitDiagnosis | None
    fit: dict[str, Any] | None
    site_groups: dict[str, Any] | None
    site_group_weights: dict[str, Any] | None
    peaks: tuple[dict[str, Any], ...]
    comparison: dict[str, Any] | None
    artifacts: dict[str, Any]
    parent_uuids: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a strict JSON-serialisable dictionary of the comparison summary."""
        return to_json_dict(self)


def _compact_fit(fit_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Extract headline fit metrics without dumping full χ(k)/χ(R) curve arrays."""
    keys = (
        "fit_type",
        "fit_space",
        "ft_params",
        "rrange",
        "kweights",
        "rmax_valid",
        "params",
        "rfactor",
        "rfactor_r",
        "rfactor_k",
        "chi_square",
        "chi2_reduced",
        "n_idp",
        "nvarys",
        "success",
        "sigma2_mode",
        "deltar_mode",
        "n_absorbers",
        "truncation_fraction",
        "units",
    )
    return {k: fit_dict[k] for k in keys if k in fit_dict}


_OPTIONAL_COMPARISON_STEPS: tuple[tuple[str, str, str], ...] = (
    ("group_sites", "site_groups", "run_site_groups"),
    ("peak_attribution", "peak_attribution", "run_attribution"),
    ("fit_site_group_weights", "site_group_weights", "run_site_weights"),
)


def _skipped_comparison_step_warnings(
    node: orm.ProcessNode, groups_summary: Mapping[str, Any] | None
) -> list[str]:
    """Return warnings for optional comparison steps that failed and were skipped."""
    called_calcs = {
        link.link_label: link.node
        for link in node.base.links.get_outgoing(link_type=LinkType.CALL_CALC).all()
        if isinstance(link.node, orm.ProcessNode)
    }
    step_warnings: list[str] = []
    for call_label, out_label, flag_input in _OPTIONAL_COMPARISON_STEPS:
        if out_label in node.outputs:
            continue
        child = called_calcs.get(call_label)
        if child is not None and not child.is_finished_ok:
            raw_reason = (child.exception or child.exit_message or "").strip()
            reason = " ".join(raw_reason.split())
            msg = f"Optional step '{call_label}' failed and was skipped"
            step_warnings.append(f"{msg}: {reason}" if reason else f"{msg}.")
            continue
        requested = bool(node.inputs[flag_input].value) if flag_input in node.inputs else False
        if not requested:
            continue
        if call_label == "fit_site_group_weights":
            n_groups = len(groups_summary.get("groups", ())) if groups_summary is not None else 0
            if n_groups < 2:
                continue
        step_warnings.append(
            f"Optional step '{call_label}' was requested but produced no '{out_label}' output."
        )
    return step_warnings


def summarise_comparison(node: orm.ProcessNode) -> ComparisonSummary:
    """Return a compact structured summary for a comparison or Fit B workchain.

    Raises:
        ValueError: If *node* is neither an ``ExafsComparisonWorkChain`` nor a
            ``StaticFitWorkChain`` node.
    """
    label = node.process_label or ""
    if label not in _COMPARISON_LABELS:
        raise ValueError(
            f"summarise_comparison() only supports {sorted(_COMPARISON_LABELS)} nodes; "
            f"node {node.pk} is {node.process_label!r}."
        )

    status = derive_status(node)
    diagnosis = diagnose(node)
    warnings: list[str] = []

    fit_out_name = "fit_ensemble" if "fit_ensemble" in node.outputs else "fit_static"
    fit_node = node.outputs[fit_out_name] if fit_out_name in node.outputs else None  # noqa: SIM401
    fit_raw = fit_node.get_dict() if fit_node is not None else None
    fit_compact = _compact_fit(fit_raw) if fit_raw is not None else None
    if fit_raw is not None:
        warnings.extend(str(w) for w in fit_raw.get("warnings", ()))

    groups_summary: dict[str, Any] | None = None
    if "site_groups" in node.outputs:
        g_raw = node.outputs.site_groups.get_dict()
        groups_summary = {
            "n_groups": g_raw.get("n_groups"),
            "n_sites": g_raw.get("n_sites"),
            "tol": g_raw.get("tol"),
            "noise_floor": g_raw.get("noise_floor"),
            "groups": [
                {
                    "group_id": g.get("group_id"),
                    "site_indices": g.get("site_indices"),
                    "weight": g.get("weight"),
                    "medoid_site": g.get("medoid_site"),
                }
                for g in g_raw.get("groups", ())
            ],
        }
        warnings.extend(str(w) for w in g_raw.get("warnings", ()))

    weights_summary: dict[str, Any] | None = None
    if "site_group_weights" in node.outputs:
        w_raw = node.outputs.site_group_weights.get_dict()
        weights_summary = {
            "rfactor_md": w_raw.get("rfactor_md"),
            "rfactor_fit": w_raw.get("rfactor_fit"),
            "n_groups": w_raw.get("n_groups"),
            "success": w_raw.get("success"),
            "weights": w_raw.get("weights"),
        }
        warnings.extend(str(w) for w in w_raw.get("warnings", ()))

    peaks_summary: list[dict[str, Any]] = []
    if "peak_attribution" in node.outputs:
        a_raw = node.outputs.peak_attribution.get_dict()
        for peak in a_raw.get("peaks", ()):
            peaks_summary.append(
                {
                    "r_peak": peak.get("r_peak"),
                    "window": peak.get("window"),
                    "height": peak.get("height"),
                    "shares": peak.get("shares"),
                    "unassigned": peak.get("unassigned"),
                }
            )
        warnings.extend(str(w) for w in a_raw.get("warnings", ()))

    comparison_block: dict[str, Any] | None = None
    if fit_raw is not None and "comparison" in fit_raw:
        comp = fit_raw["comparison"]
        b0 = dict(comp.get("b0", {}))
        b0.pop("theory", None)
        comparison_block = {
            "fit_a": comp.get("fit_a"),
            "b0": b0,
            "fit_b": comp.get("fit_b"),
        }

    artifacts: dict[str, Any] = {}
    for key in (
        "experiment",
        "static_structure",
        "static_archive",
        "static_paths",
        "fit_ensemble",
        "fit_static",
        "site_groups",
        "peak_attribution",
        "site_group_weights",
    ):
        if key in node.outputs:
            artifacts[key] = _ref(node.outputs[key])

    if label == "ExafsComparisonWorkChain" and status == "finished":
        warnings.extend(_skipped_comparison_step_warnings(node, groups_summary))

    if status in _FAILURE_STATUSES and diagnosis is not None:
        warnings.insert(0, diagnosis.cause)

    return ComparisonSummary(
        pk=node.pk,
        uuid=node.uuid,
        process_label=label,
        status=status,
        exit_code=node.exit_status,
        exit_message=node.exit_message,
        diagnosis=diagnosis,
        fit=fit_compact,
        site_groups=groups_summary,
        site_group_weights=weights_summary,
        peaks=tuple(peaks_summary),
        comparison=comparison_block,
        artifacts=artifacts,
        parent_uuids=_parent_uuids(node),
        warnings=tuple(dict.fromkeys(warnings)),
    )


def _optional_array(values: np.ndarray | None) -> np.ndarray | None:
    return None if values is None else np.asarray(values)


def _count_unique(values: list[int]) -> int | None:
    return len(set(values)) if values else None


def _finite(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


__all__ = [
    "ArtifactRef",
    "ComparisonSummary",
    "EnsembleSummary",
    "FIRST_SHELL_R_WINDOW",
    "SCHEMA_VERSION",
    "TASK_ID",
    "derive_status",
    "summarise",
    "summarise_comparison",
]
