"""ExafsArchiveData: Consolidated AiiDA data node for MD-EXAFS results (ADR 0004).

Wraps either a batch shard (batch_shard.h5) or an ensemble archive (ensemble_results.h5),
delegating spectral and path queries directly to md_exafs.hdf5.ArchiveReader.
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from aiida.orm import SinglefileData
from md_exafs.hdf5 import ArchiveReader
from md_exafs.paths import PathResult

if TYPE_CHECKING:
    from aiida_feff.data.xasdata import XasData


class ExafsArchiveData(SinglefileData):
    """Consolidated AiiDA data node for batch shards and ensemble archives (ADR 0004).

    Replaces decoupled XasData and PathContributionsData pairs with a single
    provenance node wrapping the underlying HDF5 archive.

    The file lives in the AiiDA repository, so every read has to materialise it on
    the local filesystem first.  That extraction is done once per node instance and
    cached for the instance's lifetime — reading ``k``, ``chi``, ``r`` and
    ``chir_mag`` off a freshly loaded node therefore costs one copy, not four.
    Use :meth:`reader` when making several queries in a row.
    """

    def _cached_path(self) -> Path:
        """Return a local path to the archive, extracting it at most once per instance.

        ``SinglefileData.as_path()`` is a context manager that deletes the temporary
        copy on exit, so an :class:`~md_exafs.hdf5.ArchiveReader` built inside it is
        dangling by the time the caller uses it.  We therefore own the temporary
        directory ourselves and tie its lifetime to this node instance.
        """
        cached: Path | None = getattr(self, "_archive_local_path", None)
        if cached is not None and cached.exists():
            return cached

        tmp_dir = tempfile.TemporaryDirectory(prefix="aiida-feff-archive-")
        local = Path(tmp_dir.name) / self.filename
        with self.as_path() as src:
            local.write_bytes(Path(src).read_bytes())

        # TemporaryDirectory cleans itself up when garbage collected, so holding it
        # on the node ties the extracted copy's lifetime to the node object's.
        self._archive_tmp_dir = tmp_dir
        self._archive_local_path = local
        return local

    @contextmanager
    def reader(self) -> Iterator[ArchiveReader]:
        """Yield an :class:`~md_exafs.hdf5.ArchiveReader` for this node's file.

        Preferred entry point for anything beyond a single attribute read::

            with node.reader() as archive:
                k, chi = archive.k, archive.chi
        """
        yield ArchiveReader(self._cached_path())

    @property
    def is_ensemble(self) -> bool:
        """Whether this archive is a consolidated ensemble archive."""
        return bool(ArchiveReader(self._cached_path()).is_ensemble)

    @property
    def is_shard(self) -> bool:
        """Whether this archive is a batch shard."""
        return bool(ArchiveReader(self._cached_path()).is_shard)

    @property
    def k(self) -> np.ndarray:
        """Photoelectron wavenumber grid (Å⁻¹)."""
        return ArchiveReader(self._cached_path()).k

    @property
    def chi(self) -> np.ndarray:
        """Grand ensemble average or shard mean χ(k)."""
        return ArchiveReader(self._cached_path()).chi

    @property
    def r(self) -> np.ndarray | None:
        """Fourier transform distance grid R (Å)."""
        return ArchiveReader(self._cached_path()).r

    @property
    def chir_mag(self) -> np.ndarray | None:
        """Fourier transform magnitude |χ(R)|."""
        return ArchiveReader(self._cached_path()).chir_mag

    @property
    def fourier_params(self) -> dict[str, Any] | None:
        """Fourier-transform parameters recorded for this archive, or ``None``.

        Prefers the ``fourier_params`` node attribute stamped by
        :func:`~aiida_feff.calcfunctions.archive.merge_exafs_shards`, falling
        back to :attr:`md_exafs.hdf5.ArchiveReader.fourier_params`.
        """
        recorded = self.base.attributes.get("fourier_params", None)
        if recorded is not None:
            return dict(recorded)
        reader_params = ArchiveReader(self._cached_path()).fourier_params
        return dict(reader_params) if reader_params else None

    @property
    def radius(self) -> float | None:
        """FEFF cluster radius recorded in this archive (Å), or ``None``."""
        recorded = self.base.attributes.get("radius", None)
        if recorded is not None:
            return float(recorded)
        val = ArchiveReader(self._cached_path()).radius
        return float(val) if val is not None else None

    @property
    def format_version(self) -> int:
        """HDF5 archive schema version (v4 includes ``/top_paths`` and ``radius``)."""
        recorded = self.base.attributes.get("format_version", None)
        if recorded is not None:
            return int(recorded)
        val = ArchiveReader(self._cached_path()).format_version
        return int(val) if val is not None else 0

    @property
    def n_tasks(self) -> int:
        """Number of (frame, site) tasks stored in the archive."""
        val = ArchiveReader(self._cached_path()).n_tasks
        return int(val) if val is not None else 0

    def get_top_paths(self) -> list[dict[str, Any]]:
        """Return the top ranked scattering path clusters (archive format >= 4)."""
        return list(ArchiveReader(self._cached_path()).get_top_paths())

    def iter_paths(self) -> list[PathResult]:
        """Return all scattering paths stored in the archive."""
        return list(ArchiveReader(self._cached_path()).iter_paths())

    def to_xas_data(self) -> XasData:
        """Project the grand average onto an unstored XasData node."""
        with self.reader() as archive:
            return _as_xas_data(
                archive.k,
                archive.chi,
                n_contributors=archive.n_contributors,
                chi_std=archive.chi_std,
            )

    def to_site_xas_data(self, site_idx: int) -> XasData:
        """Project one absorber site's average onto an unstored XasData node."""
        site = ArchiveReader(self._cached_path()).get_site_average(site_idx)
        out = _as_xas_data(
            site["k"],
            site["chi"],
            n_contributors=site.get("n_contributors"),
        )
        out.base.attributes.set("site_index", int(site_idx))
        return out


def _as_xas_data(
    k: np.ndarray,
    chi: np.ndarray,
    *,
    n_contributors: np.ndarray | None,
    chi_std: np.ndarray | None = None,
) -> XasData:
    """Wrap archive arrays in an XasData node, carrying the coverage with them.

    ``chi_k_count`` is the number of snapshots contributing at each k, and it
    is not flat: a snapshot whose ``chi.dat`` stopped early drops out above its
    own k_max, leaving χ(k) NaN wherever nothing contributed at all.  Anything
    reading this node needs the count to know which part of the spectrum is
    backed by the full ensemble.
    """
    from aiida_feff.data.xasdata import XasData
    from aiida_feff.versions import VERSIONS_ATTR, dependency_versions

    out = XasData()
    out.set_chi(k, chi)
    if chi_std is not None:
        out.set_array("chi_k_std", chi_std)
    if n_contributors is not None:
        out.set_array("chi_k_count", n_contributors.astype(float))
        # The ensemble size, not the per-k coverage: every snapshot that
        # contributed anywhere.  np.max is that count because a snapshot
        # contributes over a contiguous run of k starting at the bottom of
        # the grid, so the widest coverage is reached by all of them.
        out.base.attributes.set("n_snapshots", int(np.max(n_contributors)))
    out.base.attributes.set("chi_source", "feff.chi.dat")
    out.base.attributes.set(VERSIONS_ATTR, dependency_versions())
    return out


__all__ = [
    "ExafsArchiveData",
]
