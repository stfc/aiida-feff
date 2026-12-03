"""WorkChain wrapper that makes the χ(k) → χ(R) transform submittable to the daemon.

aiida-core cannot submit a process function: ``FunctionProcess`` refuses
persistence, and ``Runner.submit`` asserts against it.  A WorkChain can be
submitted, and calling :func:`~aiida_feff.calcfunctions.larch.chi_k_to_r` from
it keeps the transform's provenance in one calcfunction node.

Inputs
------
``xas_data``   spectrum to transform, e.g. ``EnsembleExafsWorkChain``'s
               ``averaged_xas.all`` or ``averaged_xas.site_NNNN``
``ft_params``  optional :class:`~aiida.orm.Dict`; any subset of
               :data:`~md_exafs.spectra.FT_DEFAULTS` (``kmin``, ``kmax``,
               ``kweight``, ``dk``, ``rmax``, ``window``), the rest default

Outputs
-------
``chir``       ArrayData with ``r``, ``chir_mag``, ``chir_re``, ``chir_im`` and
               the resolved parameters in its ``fourier_params`` attribute
"""

from __future__ import annotations

import typing as t

from aiida import orm
from aiida.engine import WorkChain

from aiida_feff.calcfunctions.larch import chi_k_to_r, resolve_ft_params
from aiida_feff.data.xasdata import XasData


def _validate_ft_params(value: orm.Dict, _port: t.Any = None) -> str | None:
    """Reject unknown FT keys at submission rather than after the daemon picks it up."""
    try:
        resolve_ft_params(value.get_dict())
    except ValueError as exc:
        return str(exc)
    return None


class ChirWorkChain(WorkChain):
    """Fourier-transform one χ(k) spectrum into a stored χ(R) node."""

    @classmethod
    def define(cls, spec) -> None:
        """Define inputs, outputs and outline."""
        super().define(spec)
        spec.input("xas_data", valid_type=XasData, help="Spectrum holding the k and chi_k arrays.")
        spec.input(
            "ft_params",
            valid_type=orm.Dict,
            default=lambda: orm.Dict({}),
            validator=_validate_ft_params,
            help="Fourier-transform parameters; unset keys take md-exafs FT_DEFAULTS.",
        )
        spec.output(
            "chir",
            valid_type=orm.ArrayData,
            help="Arrays r, chir_mag, chir_re, chir_im; parameters in 'fourier_params'.",
        )
        step: t.Any = cls
        spec.outline(step.transform)

    def transform(self) -> None:
        """Run the calcfunction and expose its output."""
        chir = chi_k_to_r(
            self.inputs.xas_data,
            self.inputs.ft_params,
            metadata={"call_link_label": "fourier_transform"},  # type: ignore[call-arg]
        )
        self.out("chir", chir)
