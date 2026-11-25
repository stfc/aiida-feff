"""Provenance-tracked experimental comparison, fitting, and attribution calcfunctions.

Every calcfunction here is a thin provenance wrapper around ``md_exafs``:

- :func:`fit_ensemble_to_experiment` — Fit A (global S₀² and ΔE₀ on the ensemble archive)
- :func:`group_ensemble_sites` — average-linkage clustering of per-site χ(R)
- :func:`attribute_ensemble_peaks` — signed peak projections by paths, sites, or site groups
- :func:`fit_site_weights_to_experiment` — simplex-constrained site-group weights
- :func:`score_external_spectrum` — score an external model against experiment
- :func:`average_trajectory_structure` — provenance-tracked averaged structure for Fit B
- :func:`fit_static_to_experiment` — Fit B using precomputed static FEFF paths from a
  single-structure :class:`~aiida_feff.workflows.ensemble.EnsembleExafsWorkChain` run
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from aiida import orm
from aiida.engine import calcfunction
from ase import Atoms
from md_exafs.attribution import group_sites, peak_attribution
from md_exafs.feff_input import FeffConfig
from md_exafs.fit import fit_ensemble, fit_site_group_weights, score_spectrum
from md_exafs.fit_static import fit_static
from md_exafs.pipeline import average_structure

from aiida_feff._json import to_json_dict
from aiida_feff.calcfunctions.archive import _as_shard_paths
from aiida_feff.data.archive import ExafsArchiveData
from aiida_feff.data.pathcontributions import PathContributionsData
from aiida_feff.data.xasdata import XasData
from aiida_feff.plan import resolve_absorber_indices
from aiida_feff.utils import trajectory_frame_indices
from aiida_feff.versions import VERSIONS_ATTR, dependency_versions

FIT_ENSEMBLE_KEYS = frozenset(
    {"ft_params", "rrange", "kweights", "fit_space", "vary", "s02", "e0_shift"}
)
GROUP_SITES_KEYS = frozenset({"ft_params", "rrange", "tol", "n_groups"})
ATTRIBUTION_KEYS = frozenset(
    {"by", "ft_params", "rrange", "prominence", "max_components", "s02", "e0_shift"}
)
SITE_WEIGHTS_KEYS = frozenset({"ft_params", "rrange", "kweights", "s02", "e0_shift"})
SCORE_SPECTRUM_KEYS = frozenset({"ft_params", "rrange", "kweights", "fit_space"})
AVERAGE_STRUCTURE_KEYS = frozenset({"step_ids", "sample_interval"})
FIT_STATIC_KEYS = frozenset(
    {
        "absorber",
        "sites",
        "radius",
        "exclude_hydrogen",
        "sigma2",
        "deltar_mode",
        "ft_params",
        "rrange",
        "kweights",
        "fit_space",
        "r_tol",
        "angle_tol",
        "match_r_tol",
        "force",
        "cluster_mode",
        "step_ids",
        "sample_interval",
    }
)
_FIT_STATIC_PASS_THROUGH = (
    "sigma2",
    "deltar_mode",
    "ft_params",
    "rrange",
    "kweights",
    "fit_space",
    "r_tol",
    "angle_tol",
    "match_r_tol",
    "force",
    "cluster_mode",
)


def validate_param_keys(params: Mapping[str, Any], valid: frozenset[str], context: str) -> None:
    """Reject unknown parameter keys loudly (silently-ignored keys are errors)."""
    unknown = sorted(set(params) - valid)
    if unknown:
        raise ValueError(f"Unknown {context} parameter(s): {unknown}. Valid keys: {sorted(valid)}.")


def _params_dict(node: orm.Dict | None, valid: frozenset[str], context: str) -> dict[str, Any]:
    raw = node.get_dict() if node is not None else {}
    validate_param_keys(raw, valid, context)
    out = dict(raw)
    if "rrange" in out and out["rrange"] is not None:
        out["rrange"] = tuple(out["rrange"])
    return out


def _xas_to_experiment(node: XasData, label: str = "experiment") -> dict[str, Any]:
    names = set(node.get_arraynames())
    if not {"k", "chi_k"} <= names:
        raise ValueError(
            f"{label} XasData must contain 'k' and 'chi_k' arrays; found {sorted(names)}."
        )
    return {
        "k": np.asarray(node.get_array("k"), dtype=float),
        "chi": np.asarray(node.get_array("chi_k"), dtype=float),
    }


def _as_result_dict(payload: Mapping[str, Any]) -> orm.Dict:
    out = orm.Dict(dict=to_json_dict(payload))
    out.base.attributes.set(VERSIONS_ATTR, dependency_versions())
    return out


def _trajectory_ase_frames(
    trajectory: orm.TrajectoryData,
    *,
    step_ids: list[int] | None = None,
    sample_interval: int = 1,
) -> list[Atoms]:
    """Build ``ase.Atoms`` frames directly from a ``TrajectoryData`` node."""
    indices = trajectory_frame_indices(
        trajectory, step_ids=step_ids, sample_interval=sample_interval
    )
    if not indices:
        raise ValueError("Trajectory selection yields no frames.")
    positions = trajectory.get_array("positions")
    cells = trajectory.get_array("cells")
    symbols = list(trajectory.base.attributes.get("symbols"))
    return [
        Atoms(symbols=symbols, positions=positions[i], cell=cells[i], pbc=True) for i in indices
    ]


@calcfunction
def fit_ensemble_to_experiment(
    archive: ExafsArchiveData,
    experiment: XasData,
    parameters: orm.Dict | None = None,
) -> orm.Dict:
    """Fit global ``S0²`` and ``ΔE0`` of an ensemble archive to experiment (Fit A)."""
    kwargs = _params_dict(parameters, FIT_ENSEMBLE_KEYS, "fit_ensemble")
    result = fit_ensemble(archive._cached_path(), _xas_to_experiment(experiment), **kwargs)
    return _as_result_dict(result)


@calcfunction
def group_ensemble_sites(
    archive: ExafsArchiveData,
    parameters: orm.Dict | None = None,
) -> orm.Dict:
    """Cluster per-site χ(R) spectra in an ensemble archive into representative groups."""
    kwargs = _params_dict(parameters, GROUP_SITES_KEYS, "group_sites")
    result = group_sites(archive._cached_path(), **kwargs)
    return _as_result_dict(result)


@calcfunction
def attribute_ensemble_peaks(
    archive: ExafsArchiveData,
    parameters: orm.Dict | None = None,
    groups: orm.Dict | None = None,
) -> orm.Dict:
    """Attribute χ(R) peaks to paths, sites, or site groups via signed projections."""
    kwargs = _params_dict(parameters, ATTRIBUTION_KEYS, "peak_attribution")
    if groups is not None:
        kwargs["groups"] = groups.get_dict()
    result = peak_attribution(archive._cached_path(), **kwargs)
    return _as_result_dict(result)


@calcfunction
def fit_site_weights_to_experiment(
    archive: ExafsArchiveData,
    experiment: XasData,
    groups: orm.Dict,
    parameters: orm.Dict | None = None,
) -> orm.Dict:
    """Fit simplex-constrained site-group weights against an experimental spectrum."""
    kwargs = _params_dict(parameters, SITE_WEIGHTS_KEYS, "fit_site_group_weights")
    result = fit_site_group_weights(
        archive._cached_path(),
        _xas_to_experiment(experiment),
        groups.get_dict(),
        **kwargs,
    )
    return _as_result_dict(result)


@calcfunction
def score_external_spectrum(
    experiment: XasData,
    model: XasData,
    parameters: orm.Dict | None = None,
) -> orm.Dict:
    """Score an external χ(k) model against experiment under md-exafs conventions."""
    kwargs = _params_dict(parameters, SCORE_SPECTRUM_KEYS, "score_spectrum")
    result = score_spectrum(
        _xas_to_experiment(experiment, "experiment"),
        _xas_to_experiment(model, "model"),
        **kwargs,
    )
    return _as_result_dict(result)


@calcfunction
def average_trajectory_structure(
    trajectory: orm.TrajectoryData,
    parameters: orm.Dict | None = None,
) -> orm.StructureData:
    """Compute the trajectory-averaged structure for Fit B static FEFF runs."""
    opts = _params_dict(parameters, AVERAGE_STRUCTURE_KEYS, "average_trajectory_structure")
    frames = _trajectory_ase_frames(
        trajectory,
        step_ids=opts.get("step_ids"),
        sample_interval=int(opts.get("sample_interval", 1)),
    )
    avg = average_structure(frames)
    out = orm.StructureData(ase=avg)
    out.base.attributes.set("n_frames_averaged", len(frames))
    out.base.attributes.set(VERSIONS_ATTR, dependency_versions())
    return out


@calcfunction
def fit_static_to_experiment(
    static_archive: ExafsArchiveData,
    trajectory: orm.TrajectoryData,
    experiment: XasData,
    parameters: orm.Dict | None = None,
    ensemble_archive: ExafsArchiveData | None = None,
    static_paths: PathContributionsData | None = None,
) -> orm.Dict:
    """Fit experiment with precomputed static FEFF paths and MD thermal σ² (Fit B).

    ``static_archive`` and ``static_paths`` come from running
    :class:`~aiida_feff.workflows.ensemble.EnsembleExafsWorkChain` on a single
    static structure with ``path_cw_threshold = 0.0`` (merged ensemble archives
    store ranked ``/top_paths`` rather than raw per-path scattering factors, so
    pass ``static_paths`` from ``outputs.path_contributions`` when available).
    When ``ensemble_archive`` is supplied, Fit A, B0, and Fit B are reported
    side by side in ``comparison``.
    """
    opts = _params_dict(parameters, FIT_STATIC_KEYS, "fit_static")

    all_paths = (
        _as_shard_paths(static_paths) if static_paths is not None else static_archive.iter_paths()
    )
    if not all_paths:
        raise ValueError(
            "No raw scattering paths available for Fit B; pass static_paths "
            "(PathContributionsData from a path_cw_threshold = 0.0 run) or a "
            "static_archive containing raw paths."
        )

    with static_archive.reader() as reader:
        site_indices = sorted(set(reader.site_indices))
        k_arr = np.asarray(reader.k, dtype=float)
        chi_arr = np.asarray(reader.chi, dtype=float)

    n_abs = len(site_indices)
    if n_abs == 0:
        raise ValueError("static_archive records no absorber sites.")
    valid_chi = np.isfinite(k_arr) & np.isfinite(chi_arr)
    mean_chi = (k_arr[valid_chi], chi_arr[valid_chi]) if valid_chi.any() else None

    radius_val = opts.get("radius", static_archive.radius)
    if radius_val is None:
        raise ValueError(
            "FEFF cluster radius is required for Fit B (pass 'radius' in parameters or "
            "use a v4 static_archive that records radius)."
        )

    frames = _trajectory_ase_frames(
        trajectory,
        step_ids=opts.get("step_ids"),
        sample_interval=int(opts.get("sample_interval", 1)),
    )
    symbols = list(frames[0].get_chemical_symbols())
    absorber_spec = opts.get("absorber", opts.get("sites", site_indices))
    absorber_indices = resolve_absorber_indices(symbols, absorber_spec)

    cfg = FeffConfig(
        radius=float(radius_val),
        exclude_hydrogen=bool(opts.get("exclude_hydrogen", False)),
    )
    fit_kwargs: dict[str, Any] = {key: opts[key] for key in _FIT_STATIC_PASS_THROUGH if key in opts}
    if ensemble_archive is not None:
        fit_kwargs["archive_path"] = ensemble_archive._cached_path()

    result = fit_static(
        frames,
        _xas_to_experiment(experiment),
        cfg,
        absorber_indices,
        precomputed_paths=(all_paths, n_abs, mean_chi),
        **fit_kwargs,
    )
    return _as_result_dict(result)


__all__ = [
    "ATTRIBUTION_KEYS",
    "AVERAGE_STRUCTURE_KEYS",
    "FIT_ENSEMBLE_KEYS",
    "FIT_STATIC_KEYS",
    "GROUP_SITES_KEYS",
    "SCORE_SPECTRUM_KEYS",
    "SITE_WEIGHTS_KEYS",
    "attribute_ensemble_peaks",
    "average_trajectory_structure",
    "fit_ensemble_to_experiment",
    "fit_site_weights_to_experiment",
    "fit_static_to_experiment",
    "group_ensemble_sites",
    "score_external_spectrum",
    "validate_param_keys",
]
