"""Larch/md-exafs-backed import and scaling of experimental XAS spectra.

Format recognition, Athena project handling, and background subtraction
delegate to :func:`md_exafs.experimental.read_experimental_spectrum`, while
retaining raw ``energy`` / ``mu`` / ``mu0`` arrays on :class:`XasData` when
present in the uploaded file so μ(E) plotting continues to work.
"""

from __future__ import annotations

import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
from aiida.engine import calcfunction
from aiida.orm import Dict, SinglefileData
from md_exafs.experimental import (
    list_athena_groups,
    read_experimental_spectrum,
    scaled_chi_arrays,
    shifted_k_mask,
)

from aiida_feff.data.xasdata import XasData
from aiida_feff.versions import VERSIONS_ATTR, dependency_versions

_VALID_IMPORT_KEYS = frozenset({"group", "autobk", "labels", "kind"})


def list_experimental_groups(source: SinglefileData) -> list[str]:
    """Return selectable Larch group labels from an Athena project upload.

    Non-Athena files represent one spectrum and return an empty list. The
    function intentionally does not create provenance: it is only used to
    populate a user-interface selector before the import calcfunction runs.
    """
    with _source_path(source) as path:
        return list_athena_groups(path)


@contextmanager
def _source_path(source: SinglefileData):
    """Yield a temporary local path for a stored uploaded file."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / source.filename
        with source.open(mode="rb") as handle, path.open("wb") as destination:
            shutil.copyfileobj(handle, destination)
        yield str(path)


def _first_array(group: Any, *names: str) -> np.ndarray | None:
    """Return the first non-empty one-dimensional Larch array among ``names``."""
    for name in names:
        value = getattr(group, name, None)
        if value is not None:
            array = np.asarray(value, dtype=float)
            if array.ndim == 1 and len(array):
                return array
    return None


def _read_raw_energy_mu(
    path: str,
    reader_name: str,
    *,
    group_name: str | None,
    labels: list[str] | str | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None] | None:
    """Read raw ``(energy, mu, mu0)`` from *path* when present, else ``None``."""
    from larch import io

    norm_labels = (
        [label.strip() for label in labels.split(",") if label.strip()]
        if isinstance(labels, str)
        else labels
    )
    if reader_name == "read_athena":
        project = io.read_athena(path, match=group_name, do_preedge=False, do_bkg=False)
        groups = [
            value
            for name, value in project.__dict__.items()
            if not name.startswith("_") and hasattr(value, "__dict__")
        ]
        if len(groups) != 1:
            return None
        grp = groups[0]
    elif reader_name == "read_ascii":
        grp = io.read_ascii(path, labels=norm_labels)
    else:
        reader = getattr(io, reader_name, None)
        if reader is None:
            return None
        grp = reader(path)

    energy = _first_array(grp, "energy", "omega")
    mu = _first_array(grp, "mu", "xmu")
    if energy is None or mu is None:
        return None
    return energy, mu, _first_array(grp, "mu0")


def _import_experimental_spectrum_impl(path: str, parameters: dict[str, Any]) -> XasData:
    """Read one experimental spectrum via ``md_exafs`` and return an unstored ``XasData``."""
    unknown = sorted(set(parameters) - _VALID_IMPORT_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown experimental import parameter(s): {unknown}. "
            f"Valid keys: {sorted(_VALID_IMPORT_KEYS)}."
        )

    selected_group = parameters.get("group") or None
    autobk = bool(parameters.get("autobk", True))
    labels = parameters.get("labels") or None
    kind = parameters.get("kind") or None

    k, chi, meta = read_experimental_spectrum(
        path,
        group=selected_group,
        autobk=autobk,
        labels=labels,
        kind=kind,
    )

    out = XasData()
    reader_name = str(meta.get("reader", ""))
    raw_mu = _read_raw_energy_mu(
        path,
        reader_name,
        group_name=meta.get("group", selected_group),
        labels=labels,
    )
    if raw_mu is not None:
        energy, mu, mu0 = raw_mu
        e0_val = float(meta["e0"]) if "e0" in meta else 0.0
        out.set_spectrum(energy, mu, mu0, e0=e0_val)

    out.set_chi(k, chi)
    out.base.attributes.set("source_kind", "experimental")
    out.base.attributes.set("larch_reader", reader_name)
    out.base.attributes.set("larch_import_options", dict(parameters))
    if "e0" in meta:
        out.base.attributes.set("e0", float(meta["e0"]))
    return out


@calcfunction
def scale_simulated_spectrum(simulated: XasData, parameters: Dict) -> XasData:
    """Store a provenance-linked, $S_0^2$/ΔE₀-scaled simulated spectrum.

    Follows Larch's sign convention ``k' = sqrt(k² + ΔE₀ / (ħ²/2m))``: a
    negative ΔE₀ drops the lowest-k points, so every array indexed by k —
    ``chi_k_std`` and any FT result carried on the node — is masked the same
    way.
    """
    options = parameters.get_dict()
    names = set(simulated.get_arraynames())
    if not {"k", "chi_k"} <= names:
        raise ValueError("Simulated spectrum has no χ(k) arrays to scale.")

    s02 = float(options.get("s02", 1.0))
    e0_shift = float(options.get("e0_shift", 0.0))

    k_in = simulated.get_array("k")
    mask = shifted_k_mask(k_in, e0_shift)
    n_k = len(k_in)

    out = XasData()
    for name in names:
        if name in ("k", "chi_k"):
            continue
        array = simulated.get_array(name)
        # Arrays sharing the k grid must be masked with it; arrays on the
        # energy grid (or any other length) are copied unchanged.
        out.set_array(name, array[mask] if array.shape[:1] == (n_k,) else array)

    k, chi = scaled_chi_arrays(k_in, simulated.get_array("chi_k"), s02, e0_shift)
    out.set_chi(k, chi)

    for key, value in simulated.base.attributes.all.items():
        if not key.startswith("array|"):
            out.base.attributes.set(key, value)
    out.base.attributes.set("comparison_s02", s02)
    out.base.attributes.set("comparison_e0_shift", e0_shift)
    return out


@calcfunction
def import_experimental_spectrum(source: SinglefileData, parameters: Dict) -> XasData:
    """Import a Larch/md-exafs-readable experimental spectrum into ``XasData``.

    ``parameters`` may set ``labels`` for plain text columns, ``group`` for an
    Athena project group, ``autobk`` to derive χ(k) from μ(E), and ``kind``.
    The original upload is retained as the input provenance node.
    """
    options = parameters.get_dict()
    with _source_path(source) as path:
        result = _import_experimental_spectrum_impl(path, options)
    result.base.attributes.set("source_file", source.filename)
    result.base.attributes.set("source_kind", "experimental")
    result.base.attributes.set(VERSIONS_ATTR, dependency_versions())
    return result


__all__ = [
    "import_experimental_spectrum",
    "list_experimental_groups",
    "scale_simulated_spectrum",
    "scaled_chi_arrays",
    "shifted_k_mask",
]
