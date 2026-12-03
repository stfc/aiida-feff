"""Pre-flight physics and cost diagnostics for :class:`EnsembleExafsWorkChain`.

Builds directly on :func:`aiida_feff.plan.resolve_ensemble_plan`: schema and
structural checks live in :mod:`aiida_feff.plan` (shared with the WorkChain's
``spec.inputs.validator``), while this module adds physics checks (cluster
census, minimum-image periodic-image check, ensemble statistics, site
consistency) and cost notes.

:func:`preflight` never stores, submits, or mutates its argument, and returns
structured facts (:class:`PreflightReport`) so callers—agents, GUIs, or
scripts—can render their own UX without parsing prose.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from aiida import orm
from aiida.engine import ProcessBuilder

from aiida_feff._json import to_json_dict
from aiida_feff.plan import (
    EnsemblePlan,
    Issue,
    ResolvedFrames,
    max_safe_mic_cutoff,
    resolve_ensemble_context,
    structure_symbols,
)
from aiida_feff.remediation import RAM_GUIDANCE_NOTE
from aiida_feff.utils import trajectory_to_structures

#: Run count above which a large fan-out warning is emitted.
_LARGE_N_FEFF_RUNS = 2000

#: Ensembles smaller than this are averaged over too few frames to trust.
_FEW_SNAPSHOTS = 10

#: Floating-point slack for radius vs inscribed-sphere bound.
_MIC_TOLERANCE = 1e-9


@dataclass(frozen=True)
class PreflightReport:
    """Result of :func:`preflight`."""

    errors: tuple[Issue, ...]
    warnings: tuple[Issue, ...]
    plan: EnsemblePlan | None
    notes: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """True when there are no errors (warnings do not block submission)."""
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        """Return a strict JSON-serialisable dictionary of the report."""
        return to_json_dict(
            {
                "ok": self.ok,
                "errors": self.errors,
                "warnings": self.warnings,
                "plan": self.plan,
                "notes": self.notes,
            }
        )


def _reference_structure(frames: ResolvedFrames, typed: dict[str, Any]) -> orm.StructureData | None:
    if frames.reference_structure is not None:
        return frames.reference_structure
    if frames.source == "trajectory" and frames.frame_indices:
        traj = typed.get("trajectory")
        if traj is not None:
            return trajectory_to_structures(traj, step_ids=[frames.frame_indices[-1]])[0]
    return None


def _cluster_census(
    structure: orm.StructureData, absorber: int, radius: float, exclude_h: bool
) -> tuple[int, int]:
    """Return ``(atoms_in_cluster, repeated_site_count)`` using pymatgen's periodic search."""
    pmg = structure.get_pymatgen_structure()
    neighbours = pmg.get_neighbors(pmg[absorber], radius)
    kept = [n for n in neighbours if not (exclude_h and n.species_string == "H")]
    indices = [n.index for n in kept]
    repeats = len(indices) - len(set(indices)) + int(absorber in indices)
    return 1 + len(kept), repeats


def _check_cluster_census(
    frames: ResolvedFrames,
    typed: dict[str, Any],
    plan: EnsemblePlan,
    errors: list[Issue],
    warnings: list[Issue],
) -> tuple[int | None, int | None]:
    try:
        ref = _reference_structure(frames, typed)
        if ref is None:
            raise ValueError("reference structure unavailable")
        atoms, repeats = _cluster_census(
            ref, plan.site_indices[0], plan.radius, plan.exclude_hydrogen
        )
    except Exception:  # noqa: BLE001
        warnings.append(
            Issue(
                "cluster_census_failed",
                "Could not count the atoms in the FEFF cluster, so atoms_per_cluster "
                "and the repeated-site count are unavailable for this input.",
                frames.source,
            )
        )
        return None, None

    if atoms == 1:
        errors.append(
            Issue(
                "cluster_has_no_scatterers",
                "The FEFF cluster holds only the absorber, so FEFF has nothing to scatter from "
                "and aborts without writing chi.dat. Use a radius beyond the nearest-neighbour "
                "distance (with exclude_hydrogen, the nearest neighbours may all be hydrogen).",
                "parameters",
            )
        )
    return atoms, repeats


def _check_periodic_images(
    frames: ResolvedFrames,
    plan: EnsemblePlan,
    repeats: int | None,
    warnings: list[Issue],
) -> None:
    inscribed = min(max_safe_mic_cutoff(cell) or 0.0 for cell in frames.cells)
    if plan.radius <= inscribed + _MIC_TOLERANCE:
        return
    detail = (
        f" The reference frame's absorber cluster already holds {repeats} repeated site(s)."
        if repeats
        else ""
    )
    warnings.append(
        Issue(
            "periodic_image_cluster",
            f"Cluster radius {plan.radius:.3f} Å is larger than the cell's inscribed radius "
            f"{inscribed:.3f} Å (half the shortest cell width). The FEFF cluster can then "
            "contain periodic images of the same atoms; their displacements are counted "
            "more than once, which correlates the disorder and biases σ² low. Use a "
            "supercell whose inscribed radius exceeds the cluster radius, or a smaller "
            f"radius.{detail}",
            "parameters",
        )
    )


def _check_ensemble_size_and_cell(frames: ResolvedFrames, warnings: list[Issue]) -> None:
    if 1 < frames.n_frames < _FEW_SNAPSHOTS:
        warnings.append(
            Issue(
                "few_snapshots",
                f"Only {frames.n_frames} snapshots; an ensemble average over fewer than "
                f"{_FEW_SNAPSHOTS} frames is noisy.",
                frames.source,
            )
        )
    if not np.allclose(frames.cells, frames.cells[0], rtol=0.0, atol=1e-8):
        warnings.append(
            Issue(
                "cell_varies",
                "The cell changes between selected frames (e.g. NPT). The absorber is resolved "
                "on the last frame, and the periodic-image check uses the smallest inscribed "
                "radius of all frames.",
                frames.source,
            )
        )


def _check_site_consistency(
    frames: ResolvedFrames,
    plan: EnsemblePlan,
    typed: dict[str, Any],
    warnings: list[Issue],
) -> None:
    reference = frames.frame_symbols[-1]
    mismatched = [
        i
        for i, symbols in enumerate(frames.frame_symbols)
        if any(symbols[s] != reference[s] for s in plan.site_indices)
    ]
    if mismatched:
        warnings.append(
            Issue(
                "absorber_species_varies",
                f"In {len(mismatched)} frame(s) (first: {mismatched[0]}) the species at the "
                "resolved absorber indices differ from the reference frame. Those frames "
                "compute a different absorber than intended.",
                frames.source,
            )
        )

    if plan.precompute_potentials:
        representative = typed.get("potential_structure")
        rep_symbols = (
            structure_symbols(representative) if representative is not None else list(reference)
        )
        rep_counts = Counter(rep_symbols)
        differing = [
            i for i, symbols in enumerate(frames.frame_symbols) if Counter(symbols) != rep_counts
        ]
        if differing:
            warnings.append(
                Issue(
                    "precompute_composition_differs",
                    f"precompute_potentials reuses one set of potentials, but {len(differing)} "
                    "frame(s) have a different composition from the potential structure.",
                    "precompute_potentials",
                )
            )


def _check_fanout(plan: EnsemblePlan, warnings: list[Issue]) -> None:
    if plan.n_feff_runs > _LARGE_N_FEFF_RUNS:
        warnings.append(
            Issue(
                "large_fanout",
                f"{plan.n_feff_runs} FEFF runs ({plan.n_frames} frame(s) x "
                f"{plan.n_sites} site(s)) exceeds the {_LARGE_N_FEFF_RUNS}-run guide. "
                "Check the trajectory selection (sample_interval or step_ids) before submitting.",
                plan.source,
            )
        )


def _build_notes(plan: EnsemblePlan) -> tuple[str, ...]:
    notes = [RAM_GUIDANCE_NOTE]
    if plan.precompute_potentials:
        notes.append(f"precompute_potentials adds {plan.n_sites} potentials-only FEFF run(s).")
    if plan.execution_mode == "batch" and plan.batch_size is not None and plan.batch_size > 0:
        notes.append(f"Batch mode submits {plan.n_jobs} FeffBatchCalculation job(s).")
    if plan.exclude_hydrogen:
        notes.append("Hydrogen is excluded from the cluster count, as build_feff_inp does.")
    return tuple(notes)


def preflight(inputs: Mapping[str, Any] | ProcessBuilder) -> PreflightReport:
    """Run pre-flight validation, physics checks, and cost planning without side effects.

    Raises:
        TypeError: If *inputs* is neither a mapping nor a ``ProcessBuilder``.
            Bad values inside a valid container are reported in ``errors``.
    """
    if not isinstance(inputs, Mapping | ProcessBuilder):
        raise TypeError(
            f"preflight expects a mapping or ProcessBuilder, got {type(inputs).__name__}."
        )

    errors: list[Issue] = []
    warnings: list[Issue] = []
    plan: EnsemblePlan | None = None
    notes: tuple[str, ...] = ()

    try:
        plan, frames, typed, plan_errors, plan_warnings = resolve_ensemble_context(inputs)
        errors.extend(plan_errors)
        warnings.extend(plan_warnings)

        if plan is not None and frames is not None:
            atoms, repeats = _check_cluster_census(frames, typed, plan, errors, warnings)
            _check_periodic_images(frames, plan, repeats, warnings)
            _check_ensemble_size_and_cell(frames, warnings)
            _check_site_consistency(frames, plan, typed, warnings)
            _check_fanout(plan, warnings)
            plan = dataclasses.replace(plan, atoms_per_cluster=atoms)
            notes = _build_notes(plan)
    except Exception as exc:  # noqa: BLE001
        errors.append(
            Issue(
                "validation_internal_error",
                f"Preflight could not finish ({type(exc).__name__}: {exc}); this is a bug in "
                "aiida-feff preflight.",
            )
        )
        plan = None
        notes = ()

    return PreflightReport(
        errors=tuple(errors),
        warnings=tuple(warnings),
        plan=plan,
        notes=notes,
    )


__all__ = [
    "EnsemblePlan",
    "Issue",
    "PreflightReport",
    "preflight",
]
