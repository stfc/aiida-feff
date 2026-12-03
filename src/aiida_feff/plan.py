"""Single source of truth for EnsembleExafsWorkChain input resolution and planning.

Both :meth:`EnsembleExafsWorkChain._validate_inputs` (AiiDA's pre-submission
spec validator) and :func:`aiida_feff.preflight.preflight` call into this
module, so hard input checks live in one place and cannot drift.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from aiida import orm
from aiida.engine import ProcessBuilder
from aiida.engine.processes.ports import InputPort, PortNamespace
from md_exafs.debye_waller import _max_safe_mic_cutoff
from md_exafs.selection import resolve_frame_absorbers

from aiida_feff._json import to_json_dict
from aiida_feff.calculations.feff import FeffCalculation
from aiida_feff.data.parameters import FeffParameters
from aiida_feff.utils import sort_frame_labels, trajectory_frame_indices

logger = logging.getLogger(__name__)

# Warn when this many absorber sites are selected (can produce huge fan-outs).
_LARGE_N_SITES = 20

#: Default scheduler resources applied by the workchain when options omit them.
DEFAULT_FEFF_RESOURCES: Mapping[str, Any] = MappingProxyType({"num_machines": 1})


@dataclass(frozen=True)
class Issue:
    """One error or warning discovered while checking inputs."""

    code: str
    message: str
    field: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a strict JSON-serialisable dictionary."""
        return to_json_dict(self)


@dataclass(frozen=True)
class EnsemblePlan:
    """Resolved execution plan for an :class:`EnsembleExafsWorkChain` submission."""

    source: Literal["trajectory", "structures"]
    selection_mode: Literal["step_ids", "sample_interval", "structures"]
    n_frames: int
    frame_indices: tuple[int, ...] | None
    step_ids: tuple[int, ...] | None
    sample_interval: int | None
    frame_labels: tuple[str, ...] | None
    absorber_spec: Any
    absorber_element: str
    site_indices: tuple[int, ...]
    n_sites: int
    edge: str
    radius: float
    exclude_hydrogen: bool
    execution_mode: Literal["serial", "batch"]
    batch_size: int | None
    n_feff_runs: int
    n_jobs: int
    precompute_potentials: bool
    store_paths: bool
    path_cw_threshold: float
    path_r_bin: float
    atoms_per_cluster: int | None = None
    defaults_used: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def to_dict(self) -> dict[str, Any]:
        """Return a strict JSON-serialisable dictionary."""
        return to_json_dict(self)


@dataclass(frozen=True)
class ResolvedFrames:
    """Lightweight frame geometry and species extracted during plan resolution.

    Does not construct ``StructureData`` or ``pymatgen.Structure`` objects for
    trajectories; callers that need the reference ``StructureData`` (e.g.
    cluster neighbour census) can materialise only the last selected frame.
    """

    source: Literal["trajectory", "structures"]
    selection_mode: Literal["step_ids", "sample_interval", "structures"]
    frame_indices: tuple[int, ...] | None
    step_ids: tuple[int, ...] | None
    sample_interval: int | None
    frame_labels: tuple[str, ...] | None
    cells: np.ndarray
    frame_symbols: tuple[tuple[str, ...], ...]
    reference_structure: orm.StructureData | None = None

    @property
    def n_frames(self) -> int:
        """Number of selected snapshots."""
        return int(len(self.cells))


# ---------------------------------------------------------------------------
# Shared scalar / structure / absorber checks
# ---------------------------------------------------------------------------


def is_integer(value: Any) -> bool:
    """True for ``int`` and numpy integers; ``bool`` and numpy bools are excluded."""
    return isinstance(value, int | np.integer) and not isinstance(value, bool | np.bool_)


def _parse_int(text: str) -> int | None:
    try:
        return int(text)
    except ValueError:
        return None


def _as_index(value: Any, spec: Any) -> int:
    if not is_integer(value):
        raise ValueError(f"absorber indices must be integers; got {value!r} in {spec!r}")
    return int(value)


def reject_negative_indices(spec: Any) -> None:
    """Raise ValueError if an absorber spec is malformed or has a negative index.

    md-exafs resolves negative indices with Python semantics, which is wrong
    for a provenance-tracked input because the stored spec would no longer
    identify the site that was computed.
    """
    candidates: list[int]
    if isinstance(spec, str):
        if not spec.strip():
            raise ValueError("absorber specification must not be empty")
        body = spec.partition(":")[2] if ":" in spec else spec
        parts = [part.strip() for part in body.split(",") if part.strip()]
        if ":" in spec and not parts:
            raise ValueError(
                f"absorber specification {spec!r} has no indices after ':'; "
                "use the bare element symbol to select every atom of that element."
            )
        candidates = [i for i in map(_parse_int, parts) if i is not None]
    elif isinstance(spec, list | tuple):
        if not spec:
            raise ValueError("absorber specification must not be empty")
        candidates = [_as_index(x, spec) for x in spec]
    elif is_integer(spec):
        candidates = [int(spec)]
    else:
        raise ValueError(f"absorbing_atoms must be int, str, or list[int]; got {spec!r}")

    negative = [i for i in candidates if i < 0]
    if negative:
        raise ValueError(
            f"Absorber indices must be non-negative; got {negative}. "
            "Negative (Python-style) indexing is rejected because the stored "
            "input would not identify the site that was computed."
        )


def structure_symbols(structure: orm.StructureData) -> list[str]:
    """Return element symbols for every site in an ordered ``StructureData``."""
    return [structure.get_kind(site.kind_name).symbols[0] for site in structure.sites]


def is_ordered_structure(structure: orm.StructureData) -> bool:
    """True when every kind in *structure* has a single species at weight 1."""
    return all(len(k.symbols) == 1 and abs(k.weights[0] - 1.0) < 1e-12 for k in structure.kinds)


def max_safe_mic_cutoff(cell: np.ndarray) -> float | None:
    """Return half the shortest perpendicular width of *cell*, or ``None`` if degenerate."""
    return _max_safe_mic_cutoff(cell)


def resolve_absorber_indices(symbols: Sequence[str], spec: Any) -> list[int]:
    """Resolve *spec* against a sequence of element symbols without pymatgen."""
    reject_negative_indices(spec)
    if isinstance(spec, np.integer):
        spec = int(spec)
    indices: list[int] = resolve_frame_absorbers(list(symbols), spec)
    if len(indices) > _LARGE_N_SITES:
        logger.warning(
            "Number of absorber sites (%d) is large — this will produce a very "
            "large fan-out. Consider passing an explicit subset of indices.",
            len(indices),
        )
    return indices


def resolve_absorber_sites(structure: orm.StructureData, spec: int | str | list) -> list[int]:
    """Resolve an absorber specification on *structure* to validated 0-based indices."""
    return resolve_absorber_indices(structure_symbols(structure), spec)


def check_step_id_types(step_ids: Iterable[Any]) -> None:
    """Raise ValueError unless every trajectory step ID is an integer."""
    bad = [step_id for step_id in step_ids if not is_integer(step_id)]
    if bad:
        raise ValueError(f"trajectory step IDs must be integers; got {bad}")


def check_absorbing_atom(index: Any, n_atoms: int) -> None:
    """Raise ValueError unless *index* is an integer in ``[0, n_atoms)``."""
    if not is_integer(index):
        raise ValueError(f"absorbing_atom must be an integer; got {index!r}")
    if not 0 <= int(index) < n_atoms:
        raise ValueError(
            f"absorbing_atom {int(index)} is out of range for a structure with "
            f"{n_atoms} atom(s); valid indices are 0 to {n_atoms - 1}."
        )


def check_frames_host_sites(n_atoms: Sequence[int], site_indices: Sequence[int]) -> None:
    """Raise ValueError if any frame has too few atoms for *site_indices*."""
    shortest = min(range(len(n_atoms)), key=n_atoms.__getitem__)
    if max(site_indices) >= n_atoms[shortest]:
        raise ValueError(
            f"Absorber index {max(site_indices)} does not exist in frame {shortest}, which has "
            f"{n_atoms[shortest]} atoms. Every frame needs the resolved absorber indices."
        )


def check_path_r_bin(value: float) -> None:
    """Raise ValueError unless the path bin width is finite and positive (Å)."""
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"path_r_bin must be a finite number greater than 0; got {value}")


def check_potential_structure(structure: orm.StructureData, site_indices: Sequence[int]) -> None:
    """Raise ValueError if *structure* cannot host potential runs for *site_indices*."""
    needed = max(site_indices) + 1
    n_atoms = len(structure.sites)
    if n_atoms < needed:
        raise ValueError(
            f"potential_structure has {n_atoms} atom(s) but absorber site "
            f"{needed - 1} is requested; it needs at least {needed}."
        )
    if not is_ordered_structure(structure):
        raise ValueError("potential_structure has partial occupancy; FEFF needs an ordered cell.")
    cell = np.asarray(structure.cell, dtype=float)
    if not np.isfinite(cell).all() or max_safe_mic_cutoff(cell) is None:
        raise ValueError("potential_structure has a degenerate cell (zero or non-finite volume).")


def check_scheduler_options(options: Mapping[str, Any]) -> None:
    """Reject scheduler options that :class:`FeffCalculation` would refuse."""
    spec_inputs: Any = FeffCalculation.spec().inputs
    port = spec_inputs["metadata"]["options"]
    error = port.validate({"resources": dict(DEFAULT_FEFF_RESOURCES), **options})
    if error is not None:
        raise ValueError(f"Invalid scheduler options: {error}")


# ---------------------------------------------------------------------------
# Spec-driven input resolution
# ---------------------------------------------------------------------------


def _default_workchain_inputs_spec() -> PortNamespace:
    from aiida_feff.workflows.ensemble import EnsembleExafsWorkChain

    return EnsembleExafsWorkChain.spec().inputs


def _port_default_value(port: InputPort) -> Any:
    if not port.has_default():
        return None
    default = port.default() if callable(port.default) else port.default
    return default.value if hasattr(default, "value") else default


def _extract_inputs(inputs: Any) -> dict[str, Any]:
    if isinstance(inputs, ProcessBuilder):
        raw = inputs._inputs(prune=True)
    elif isinstance(inputs, Mapping):
        raw = dict(inputs)
    else:
        raise TypeError(f"Expected a mapping or ProcessBuilder, got {type(inputs).__name__}.")
    return {key: value for key, value in raw.items() if value is not None}


def _check_schema(
    data: dict[str, Any],
    spec_inputs: PortNamespace,
    errors: list[Issue],
) -> dict[str, Any]:
    """Validate input names, requiredness and types against the WorkChain spec."""
    known = set(spec_inputs.keys()) | {"metadata"}
    for name in sorted(set(data) - known):
        errors.append(
            Issue("unknown_input", f"'{name}' is not an input of EnsembleExafsWorkChain.", name)
        )

    for name, port in spec_inputs.items():
        if (
            isinstance(port, InputPort)
            and port.required
            and not port.has_default()
            and name not in data
        ):
            errors.append(Issue(f"missing_{name}", f"Required input '{name}' is missing.", name))

    typed: dict[str, Any] = {}
    for name, value in data.items():
        if name == "metadata":
            continue
        if name not in spec_inputs:
            continue
        port = spec_inputs[name]
        if name == "structures":
            ok = isinstance(value, Mapping) and all(
                isinstance(label, str) and isinstance(s, orm.StructureData)
                for label, s in value.items()
            )
            if not ok:
                errors.append(
                    Issue(
                        "invalid_input_type",
                        "'structures' must map frame labels (strings) to StructureData nodes.",
                        "structures",
                    )
                )
            elif not value:
                errors.append(Issue("no_structure_source", "'structures' is empty.", "structures"))
            else:
                typed[name] = dict(value)
            continue

        if (
            isinstance(port, InputPort)
            and port.valid_type is not None
            and not isinstance(value, port.valid_type)
        ):
            expected = (
                ", ".join(t.__name__ for t in port.valid_type)
                if isinstance(port.valid_type, tuple)
                else port.valid_type.__name__
            )
            errors.append(
                Issue(
                    "invalid_input_type",
                    f"'{name}' must be {expected}, got {type(value).__name__}.",
                    name,
                )
            )
            continue
        typed[name] = value
    return typed


def _check_parameters(typed: dict[str, Any], errors: list[Issue]) -> FeffParameters | None:
    params: FeffParameters | None = typed.get("parameters")
    if params is None:
        return None
    try:
        params.validate()
    except (ValueError, TypeError) as exc:
        errors.append(Issue("invalid_parameters", str(exc), "parameters"))
        return None
    return params


def _check_modes_and_scalars(
    data: dict[str, Any],
    typed: dict[str, Any],
    errors: list[Issue],
    warnings: list[Issue],
) -> None:
    python_code = typed.get("python_code")
    threshold = float(typed["path_cw_threshold"].value) if "path_cw_threshold" in typed else -1.0
    if not math.isfinite(threshold):
        errors.append(
            Issue(
                "invalid_path_cw_threshold",
                f"path_cw_threshold must be a finite number, got {threshold}.",
                "path_cw_threshold",
            )
        )
    elif threshold >= 0 and python_code is None:
        errors.append(
            Issue(
                "paths_require_python_code",
                "path_cw_threshold >= 0 stores per-path data, and the remote interpreter "
                "('python_code') is needed to aggregate it.",
                "python_code",
            )
        )

    if "path_r_bin" in typed:
        try:
            check_path_r_bin(float(typed["path_r_bin"].value))
        except ValueError as exc:
            errors.append(Issue("invalid_path_r_bin", str(exc), "path_r_bin"))

    if "options" in typed:
        try:
            check_scheduler_options(dict(typed["options"].get_dict()))
        except ValueError as exc:
            errors.append(Issue("invalid_options", str(exc), "options"))

    if "batch_size" not in data:
        for name in ("clean_scratch", "stream_chunk_size", "n_workers"):
            if name in data:
                warnings.append(
                    Issue(
                        "batch_option_ignored",
                        f"'{name}' only applies in batch mode (batch_size) and is ignored here.",
                        name,
                    )
                )
        return

    if "batch_size" in typed and typed["batch_size"].value < 1:
        errors.append(
            Issue(
                "invalid_batch_size",
                f"batch_size must be >= 1, got {typed['batch_size'].value}.",
                "batch_size",
            )
        )
    if "n_workers" in typed and typed["n_workers"].value < 1:
        errors.append(
            Issue(
                "invalid_n_workers",
                f"n_workers must be >= 1, got {typed['n_workers'].value}.",
                "n_workers",
            )
        )
    if python_code is None:
        errors.append(
            Issue(
                "batch_requires_python_code",
                "batch_size requires 'python_code': it runs the batch driver.",
                "python_code",
            )
        )
    code = typed.get("code")
    if code is not None and getattr(code, "filepath_executable", None) is None:
        errors.append(
            Issue(
                "batch_requires_installed_code",
                "Batch mode drives FEFF through a shell wrapper and needs a code with a "
                "concrete filepath_executable (an InstalledCode).",
                "code",
            )
        )


def _positions_are_usable(positions: np.ndarray, errors: list[Issue]) -> bool:
    if positions.ndim != 3 or positions.shape[2] != 3:
        errors.append(
            Issue(
                "trajectory_bad_positions",
                f"positions must be (steps, atoms, 3); got shape {positions.shape}.",
                "trajectory",
            )
        )
        return False
    if not np.isfinite(positions).all():
        errors.append(
            Issue(
                "trajectory_bad_positions",
                "positions contain NaN or infinite values.",
                "trajectory",
            )
        )
        return False
    if positions.shape[1] == 0:
        errors.append(
            Issue("empty_structure", "The trajectory frames contain no atoms.", "trajectory")
        )
        return False
    return True


def _trajectory_is_well_formed(traj: orm.TrajectoryData, errors: list[Issue]) -> bool:
    arrays = traj.get_arraynames()
    usable = True
    for name, code in (
        ("positions", "trajectory_missing_positions"),
        ("cells", "trajectory_missing_cells"),
    ):
        if name not in arrays:
            errors.append(Issue(code, f"TrajectoryData has no '{name}' array.", "trajectory"))
            usable = False
    symbols = traj.base.attributes.get("symbols", None)
    if symbols is None:
        errors.append(
            Issue("trajectory_missing_symbols", "TrajectoryData has no symbols.", "trajectory")
        )
        usable = False
    if not usable:
        return False

    positions = traj.get_array("positions")
    cells = traj.get_array("cells")
    if not _positions_are_usable(positions, errors):
        return False
    if len(symbols) != positions.shape[1]:
        errors.append(
            Issue(
                "trajectory_symbols_mismatch",
                f"TrajectoryData has {len(symbols)} symbols but "
                f"{positions.shape[1]} atoms per frame.",
                "trajectory",
            )
        )
        return False
    n_steps = positions.shape[0]
    if cells.shape != (n_steps, 3, 3):
        errors.append(
            Issue(
                "trajectory_cells_mismatch",
                f"'cells' has shape {cells.shape}; expected ({n_steps}, 3, 3).",
                "trajectory",
            )
        )
        return False
    return True


def _validate_step_ids(
    requested: list[Any],
    traj: orm.TrajectoryData,
    errors: list[Issue],
    warnings: list[Issue],
) -> tuple[int, ...] | None:
    if not requested:
        errors.append(
            Issue("empty_step_ids", "At least one trajectory step ID must be supplied.", "step_ids")
        )
        return None
    try:
        check_step_id_types(requested)
    except ValueError as exc:
        errors.append(Issue("invalid_step_ids", str(exc), "step_ids"))
        return None
    if "steps" not in traj.get_arraynames():
        errors.append(
            Issue(
                "trajectory_missing_steps",
                "step_ids were given but the TrajectoryData has no 'steps' array.",
                "trajectory",
            )
        )
        return None
    known = {int(s) for s in traj.get_stepids()}
    unknown = [s for s in requested if s not in known]
    if unknown:
        errors.append(
            Issue("unknown_step_ids", f"Unknown trajectory step IDs: {unknown}.", "step_ids")
        )
        return None
    if len(set(requested)) < len(requested):
        warnings.append(
            Issue(
                "duplicate_step_ids",
                "step_ids contains duplicates; each duplicate collapses into one frame, "
                "and frames run in trajectory order.",
                "step_ids",
            )
        )
    return tuple(int(s) for s in requested)


def _resolve_trajectory_frames(
    data: dict[str, Any],
    typed: dict[str, Any],
    errors: list[Issue],
    warnings: list[Issue],
) -> ResolvedFrames | None:
    traj: orm.TrajectoryData = typed["trajectory"]
    if not _trajectory_is_well_formed(traj, errors):
        return None

    step_ids: tuple[int, ...] | None = None
    interval: int | None = None
    if "step_ids" in typed:
        if "sample_interval" in data:
            warnings.append(
                Issue(
                    "input_ignored",
                    "step_ids takes precedence; sample_interval is not used.",
                    "sample_interval",
                )
            )
        step_ids = _validate_step_ids(typed["step_ids"].get_list(), traj, errors, warnings)
        if step_ids is None:
            return None
    else:
        interval = int(typed["sample_interval"].value) if "sample_interval" in typed else 1
        if interval < 1:
            errors.append(
                Issue(
                    "invalid_sample_interval",
                    f"sample_interval must be >= 1, got {interval}.",
                    "sample_interval",
                )
            )
            return None

    unique = trajectory_frame_indices(
        traj, list(step_ids) if step_ids is not None else None, interval or 1
    )
    if not unique:
        errors.append(
            Issue("no_snapshots", "The trajectory selection yields no frames.", "trajectory")
        )
        return None

    symbols = tuple(traj.base.attributes.get("symbols"))
    cells = np.asarray(traj.get_array("cells")[unique], dtype=float)
    return ResolvedFrames(
        source="trajectory",
        selection_mode="step_ids" if step_ids is not None else "sample_interval",
        frame_indices=tuple(unique),
        step_ids=step_ids,
        sample_interval=interval,
        frame_labels=None,
        cells=cells,
        frame_symbols=tuple(symbols for _ in unique),
    )


def _resolve_structure_frames(
    data: dict[str, Any],
    typed: dict[str, Any],
    errors: list[Issue],
    warnings: list[Issue],
) -> ResolvedFrames | None:
    for name in ("step_ids", "sample_interval"):
        if name in data:
            warnings.append(
                Issue(
                    "input_ignored",
                    f"'{name}' only applies to a trajectory input and is ignored for 'structures'.",
                    name,
                )
            )
    mapping: dict[str, orm.StructureData] = typed["structures"]
    labels = tuple(sort_frame_labels(mapping.keys()))
    structures = [mapping[key] for key in labels]
    for structure in structures:
        if not structure.sites:
            errors.append(Issue("empty_structure", "A structure has no atoms.", "structures"))
            return None
        if not is_ordered_structure(structure):
            errors.append(
                Issue(
                    "disordered_structure",
                    "A structure has partial occupancy; FEFF needs an ordered structure.",
                    "structures",
                )
            )
            return None
    try:
        cells = np.asarray([np.asarray(s.cell, dtype=float) for s in structures])
        frame_symbols = tuple(tuple(structure_symbols(s)) for s in structures)
    except Exception as exc:  # noqa: BLE001
        errors.append(
            Issue("structures_unreadable", f"The structures could not be read: {exc}", "structures")
        )
        return None
    return ResolvedFrames(
        source="structures",
        selection_mode="structures",
        frame_indices=None,
        step_ids=None,
        sample_interval=None,
        frame_labels=labels,
        cells=cells,
        frame_symbols=frame_symbols,
        reference_structure=structures[-1],
    )


def _resolve_frames(
    data: dict[str, Any],
    typed: dict[str, Any],
    errors: list[Issue],
    warnings: list[Issue],
) -> ResolvedFrames | None:
    has_trajectory = "trajectory" in typed
    has_structures = "structures" in typed
    if has_trajectory and has_structures:
        errors.append(
            Issue(
                "both_structure_sources",
                "Supply either 'structures' or 'trajectory', not both.",
                "trajectory",
            )
        )
        return None
    if has_trajectory:
        frames = _resolve_trajectory_frames(data, typed, errors, warnings)
    elif has_structures:
        frames = _resolve_structure_frames(data, typed, errors, warnings)
    else:
        if "trajectory" not in data and "structures" not in data:
            errors.append(
                Issue(
                    "no_structure_source",
                    "Either 'structures' or 'trajectory' must be supplied.",
                    "structures",
                )
            )
        return None

    if frames is None:
        return None

    for cell in frames.cells:
        if not np.isfinite(cell).all() or max_safe_mic_cutoff(cell) is None:
            errors.append(
                Issue(
                    "degenerate_cell",
                    "A selected frame has a zero-volume or non-finite cell; a periodic FEFF "
                    "cluster needs a cell.",
                    frames.source,
                )
            )
            return None
    return frames


def _resolve_sites(
    frames: ResolvedFrames,
    params: FeffParameters,
    errors: list[Issue],
    warnings: list[Issue],
) -> tuple[list[int], Any, bool] | None:
    """Return ``(site_indices, absorber_spec, used_default_absorber)`` or ``None``."""
    d = params.get_dict()
    exclude_h = bool(d.get("exclude_hydrogen", False))
    spec = d.get("absorbing_atoms")
    reference_symbols = frames.frame_symbols[-1]
    used_default = False

    if spec is not None:
        if "absorbing_atom" in d:
            warnings.append(
                Issue(
                    "absorbing_atom_ignored",
                    "absorbing_atoms is set, so absorbing_atom is ignored.",
                    "parameters",
                )
            )
        try:
            sites = resolve_absorber_indices(reference_symbols, spec)
        except (ValueError, TypeError) as exc:
            errors.append(Issue("absorber_unresolved", str(exc), "parameters"))
            return None
        absorber_spec: Any = spec
    else:
        used_default = "absorbing_atom" not in d
        index = d.get("absorbing_atom", 0)
        try:
            check_absorbing_atom(index, len(reference_symbols))
        except ValueError as exc:
            errors.append(Issue("absorber_unresolved", str(exc), "parameters"))
            return None
        sites = [int(index)]
        absorber_spec = int(index)

    try:
        check_frames_host_sites([len(s) for s in frames.frame_symbols], sites)
    except ValueError as exc:
        errors.append(Issue("absorber_unresolved", str(exc), frames.source))
        return None

    element = reference_symbols[sites[0]]
    if exclude_h and element == "H":
        errors.append(
            Issue(
                "absorber_is_hydrogen",
                "The absorber is hydrogen, but exclude_hydrogen removes it before FEFF runs.",
                "parameters",
            )
        )
        return None
    return sites, absorber_spec, used_default


def _check_potential_structure(
    typed: dict[str, Any],
    sites: list[int] | None,
    errors: list[Issue],
    warnings: list[Issue],
) -> None:
    if "potential_structure" not in typed:
        return
    precompute = "precompute_potentials" in typed and bool(typed["precompute_potentials"].value)
    if not precompute:
        warnings.append(
            Issue(
                "input_ignored",
                "potential_structure is only used when precompute_potentials is True, so it is "
                "ignored here.",
                "potential_structure",
            )
        )
        return
    if sites is None:
        return
    try:
        check_potential_structure(typed["potential_structure"], sites)
    except ValueError as exc:
        errors.append(Issue("invalid_potential_structure", str(exc), "potential_structure"))


def resolve_ensemble_context(
    inputs: Mapping[str, Any] | ProcessBuilder,
    *,
    spec_inputs: PortNamespace | None = None,
) -> tuple[
    EnsemblePlan | None,
    ResolvedFrames | None,
    dict[str, Any],
    tuple[Issue, ...],
    tuple[Issue, ...],
]:
    """Resolve *inputs* into ``(plan, frames, typed_inputs, errors, warnings)``.

    Internal companion to :func:`resolve_ensemble_plan` that also exposes the
    extracted frame geometry and typed inputs for physics diagnostics in
    :mod:`aiida_feff.preflight`.
    """
    data = _extract_inputs(inputs)
    namespace = spec_inputs if spec_inputs is not None else _default_workchain_inputs_spec()
    errors: list[Issue] = []
    warnings: list[Issue] = []

    typed = _check_schema(data, namespace, errors)
    params = _check_parameters(typed, errors)
    _check_modes_and_scalars(data, typed, errors, warnings)
    frames = _resolve_frames(data, typed, errors, warnings)

    resolved_sites: tuple[list[int], Any, bool] | None = None
    if frames is not None and params is not None:
        resolved_sites = _resolve_sites(frames, params, errors, warnings)
    sites = resolved_sites[0] if resolved_sites is not None else None
    _check_potential_structure(typed, sites, errors, warnings)

    if frames is None or params is None or resolved_sites is None:
        return None, frames, typed, tuple(errors), tuple(warnings)

    site_list, absorber_spec, used_default_absorber = resolved_sites
    d = params.get_dict()

    defaults_used: dict[str, Any] = {}
    if frames.source == "trajectory" and frames.step_ids is None and "sample_interval" not in typed:
        defaults_used["sample_interval"] = 1
    if used_default_absorber:
        defaults_used["absorbing_atom"] = 0
    for port_name in ("path_cw_threshold", "path_r_bin", "precompute_potentials"):
        if port_name not in typed and port_name in namespace:
            port = namespace[port_name]
            if isinstance(port, InputPort):
                defaults_used[port_name] = _port_default_value(port)

    threshold = float(typed["path_cw_threshold"].value) if "path_cw_threshold" in typed else -1.0
    path_r_bin = float(typed["path_r_bin"].value) if "path_r_bin" in typed else 0.15
    precompute = (
        bool(typed["precompute_potentials"].value) if "precompute_potentials" in typed else False
    )
    batch_size = int(typed["batch_size"].value) if "batch_size" in typed else None
    execution_mode: Literal["serial", "batch"] = "batch" if "batch_size" in data else "serial"

    n_feff_runs = frames.n_frames * len(site_list)
    if execution_mode == "batch" and batch_size is not None and batch_size > 0:
        n_jobs = -(-n_feff_runs // batch_size)
    else:
        n_jobs = n_feff_runs

    plan = EnsemblePlan(
        source=frames.source,
        selection_mode=frames.selection_mode,
        n_frames=frames.n_frames,
        frame_indices=frames.frame_indices,
        step_ids=frames.step_ids,
        sample_interval=frames.sample_interval,
        frame_labels=frames.frame_labels,
        absorber_spec=absorber_spec,
        absorber_element=frames.frame_symbols[-1][site_list[0]],
        site_indices=tuple(site_list),
        n_sites=len(site_list),
        edge=params.edge,
        radius=params.radius,
        exclude_hydrogen=bool(d.get("exclude_hydrogen", False)),
        execution_mode=execution_mode,
        batch_size=batch_size,
        n_feff_runs=n_feff_runs,
        n_jobs=n_jobs,
        precompute_potentials=precompute,
        store_paths=math.isfinite(threshold) and threshold >= 0,
        path_cw_threshold=threshold,
        path_r_bin=path_r_bin,
        defaults_used=MappingProxyType(defaults_used),
    )
    return plan, frames, typed, tuple(errors), tuple(warnings)


def resolve_ensemble_plan(
    inputs: Mapping[str, Any] | ProcessBuilder,
    *,
    spec_inputs: PortNamespace | None = None,
) -> tuple[EnsemblePlan | None, tuple[Issue, ...], tuple[Issue, ...]]:
    """Resolve *inputs* into ``(plan, errors, warnings)`` without side effects.

    Raises:
        TypeError: If *inputs* is neither a mapping nor a ``ProcessBuilder``.
    """
    plan, _frames, _typed, errors, warnings = resolve_ensemble_context(
        inputs, spec_inputs=spec_inputs
    )
    return plan, errors, warnings


__all__ = [
    "DEFAULT_FEFF_RESOURCES",
    "EnsemblePlan",
    "Issue",
    "ResolvedFrames",
    "check_absorbing_atom",
    "check_frames_host_sites",
    "check_path_r_bin",
    "check_potential_structure",
    "check_scheduler_options",
    "is_integer",
    "is_ordered_structure",
    "max_safe_mic_cutoff",
    "reject_negative_indices",
    "resolve_absorber_indices",
    "resolve_absorber_sites",
    "resolve_ensemble_context",
    "resolve_ensemble_plan",
    "structure_symbols",
]
