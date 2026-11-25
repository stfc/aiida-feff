"""Daemon-submittable WorkChain for experimental EXAFS fitting and attribution.

Wraps the md-exafs comparison pipeline so it can be submitted to an AiiDA daemon
with full provenance tracking:

1. Optionally import ``experiment_file`` (:class:`~aiida.orm.SinglefileData`)
   into :class:`~aiida_feff.data.xasdata.XasData` via
   :func:`~aiida_feff.calcfunctions.experimental.import_experimental_spectrum`.
2. Fit global ``S0²`` and ``ΔE0`` of the ensemble archive to experiment
   (:func:`~aiida_feff.calcfunctions.comparison.fit_ensemble_to_experiment`, Fit A).
3. Optionally cluster per-site χ(R) spectra
   (:func:`~aiida_feff.calcfunctions.comparison.group_ensemble_sites`).
4. Optionally attribute χ(R) peaks using Fit A's ``S0²`` and ``ΔE0``
   (:func:`~aiida_feff.calcfunctions.comparison.attribute_ensemble_peaks`).
5. Optionally fit simplex-constrained site-group weights when at least two
   site groups exist
   (:func:`~aiida_feff.calcfunctions.comparison.fit_site_weights_to_experiment`).
"""

from __future__ import annotations

import typing as t
from types import MappingProxyType

from aiida import orm
from aiida.engine import WorkChain

from aiida_feff.calcfunctions.comparison import (
    ATTRIBUTION_KEYS,
    FIT_ENSEMBLE_KEYS,
    GROUP_SITES_KEYS,
    attribute_ensemble_peaks,
    fit_ensemble_to_experiment,
    fit_site_weights_to_experiment,
    group_ensemble_sites,
    validate_param_keys,
)
from aiida_feff.calcfunctions.experimental import _VALID_IMPORT_KEYS, import_experimental_spectrum
from aiida_feff.data.archive import ExafsArchiveData
from aiida_feff.data.xasdata import XasData
from aiida_feff.remediation import ExitCodeGuidance


class ExafsComparisonWorkChain(WorkChain):
    """Compare an ensemble EXAFS archive against an experimental spectrum."""

    EXIT_CODE_GUIDANCE = MappingProxyType(
        {
            300: ExitCodeGuidance(
                cause="Importing the experimental spectrum failed.",
                remedy=(
                    "Check import_params (labels, group, autobk, kind) and verify the uploaded "
                    "file is readable by Larch / md_exafs.experimental.read_experimental_spectrum."
                ),
            ),
            301: ExitCodeGuidance(
                cause="Ensemble fitting (Fit A) failed against the experimental spectrum.",
                remedy=(
                    "Check that the archive is a consolidated ensemble archive, that the "
                    "experimental spectrum holds finite k/chi_k arrays covering the FT window, "
                    "and that fit_params are valid."
                ),
            ),
        }
    )

    @staticmethod
    def _validate_inputs(value, _port_namespace) -> str | None:
        if value is None:
            return None
        has_xas = "experiment" in value
        has_file = "experiment_file" in value
        if has_xas == has_file:
            return (
                "Supply exactly one of 'experiment' (XasData) or 'experiment_file' "
                "(SinglefileData)."
            )
        if has_xas and "import_params" in value and value["import_params"].get_dict():
            return "'import_params' applies only when 'experiment_file' is supplied."

        checks = (
            ("import_params", _VALID_IMPORT_KEYS, "import_params"),
            ("fit_params", FIT_ENSEMBLE_KEYS, "fit_params"),
            ("group_params", GROUP_SITES_KEYS, "group_params"),
            ("attribution_params", ATTRIBUTION_KEYS, "attribution_params"),
        )
        for key, valid_keys, label in checks:
            if key in value:
                try:
                    validate_param_keys(value[key].get_dict(), valid_keys, label)
                except ValueError as exc:
                    return str(exc)

        archive: ExafsArchiveData | None = value.get("archive")
        if archive is not None and not archive.is_ensemble:
            return "'archive' must be a consolidated ensemble archive, not a batch shard."
        return None

    @classmethod
    def define(cls, spec) -> None:
        """Define inputs, outputs, exit codes and outline."""
        super().define(spec)

        spec.input(
            "archive",
            valid_type=ExafsArchiveData,
            help="Consolidated ensemble archive from EnsembleExafsWorkChain.",
        )
        spec.input(
            "experiment",
            valid_type=XasData,
            required=False,
            help=(
                "Experimental spectrum (k and chi_k arrays). "
                "Mutually exclusive with experiment_file."
            ),
        )
        spec.input(
            "experiment_file",
            valid_type=orm.SinglefileData,
            required=False,
            help="Raw experimental file (Athena .prj or ASCII) to import via Larch.",
        )
        spec.input(
            "import_params",
            valid_type=orm.Dict,
            default=lambda: orm.Dict({}),
            help="Optional import options (group, autobk, labels, kind) for experiment_file.",
        )
        spec.input(
            "fit_params",
            valid_type=orm.Dict,
            default=lambda: orm.Dict({}),
            help=(
                "Parameters for fit_ensemble "
                "(ft_params, rrange, kweights, fit_space, vary, s02, e0_shift)."
            ),
        )
        spec.input(
            "group_params",
            valid_type=orm.Dict,
            default=lambda: orm.Dict({}),
            help="Parameters for group_sites (ft_params, rrange, tol, n_groups).",
        )
        spec.input(
            "attribution_params",
            valid_type=orm.Dict,
            default=lambda: orm.Dict({}),
            help=(
                "Parameters for peak_attribution "
                "(by, ft_params, rrange, prominence, max_components)."
            ),
        )
        spec.input(
            "run_site_groups",
            valid_type=orm.Bool,
            default=lambda: orm.Bool(True),
            help="Whether to cluster per-site χ(R) spectra into site groups.",
        )
        spec.input(
            "run_attribution",
            valid_type=orm.Bool,
            default=lambda: orm.Bool(True),
            help="Whether to compute signed peak attribution using Fit A's S₀² and ΔE₀.",
        )
        spec.input(
            "run_site_weights",
            valid_type=orm.Bool,
            default=lambda: orm.Bool(True),
            help="Whether to fit simplex-constrained site-group weights when >= 2 groups exist.",
        )

        spec.output(
            "experiment", valid_type=XasData, help="Experimental spectrum used for fitting."
        )
        spec.output("fit_ensemble", valid_type=orm.Dict, help="Fit A (S₀², ΔE₀) result dictionary.")
        spec.output(
            "site_groups",
            valid_type=orm.Dict,
            required=False,
            help="Site-clustering result from group_sites.",
        )
        spec.output(
            "peak_attribution",
            valid_type=orm.Dict,
            required=False,
            help="Signed peak-attribution result from peak_attribution.",
        )
        spec.output(
            "site_group_weights",
            valid_type=orm.Dict,
            required=False,
            help="Simplex-constrained site-group weight fit (emitted when >= 2 site groups exist).",
        )

        spec.exit_code(
            300, "ERROR_EXPERIMENT_IMPORT_FAILED", message="Experimental import failed: {reason}."
        )
        spec.exit_code(
            301, "ERROR_FIT_FAILED", message="Ensemble fit against experiment failed: {reason}."
        )

        spec.inputs.validator = cls._validate_inputs

        step: t.Any = cls
        spec.outline(
            step.prepare_experiment,
            step.run_fit_ensemble,
            step.run_attribution_and_weights,
        )

    def prepare_experiment(self):
        """Import ``experiment_file`` if supplied, else use ``experiment`` directly."""
        if "experiment" in self.inputs:
            self.ctx.experiment = self.inputs.experiment
            self.out("experiment", self.inputs.experiment)
            return None
        try:
            exp = import_experimental_spectrum(
                self.inputs.experiment_file,
                self.inputs.import_params,
                metadata={"call_link_label": "import_experiment"},  # type: ignore[call-arg]
            )
        except Exception as exc:  # noqa: BLE001
            self.report(f"Experimental import failed: {exc}")
            return self.exit_codes.ERROR_EXPERIMENT_IMPORT_FAILED.format(reason=str(exc))
        self.ctx.experiment = exp
        self.out("experiment", exp)
        return None

    def run_fit_ensemble(self):
        """Run Fit A (global S₀² and ΔE₀) on the ensemble archive."""
        try:
            fit_node = fit_ensemble_to_experiment(
                self.inputs.archive,
                self.ctx.experiment,
                self.inputs.fit_params,
                metadata={"call_link_label": "fit_ensemble"},  # type: ignore[call-arg]
            )
        except Exception as exc:  # noqa: BLE001
            self.report(f"fit_ensemble failed: {exc}")
            return self.exit_codes.ERROR_FIT_FAILED.format(reason=str(exc))
        self.ctx.fit_ensemble = fit_node
        self.out("fit_ensemble", fit_node)
        return None

    def run_attribution_and_weights(self) -> None:
        """Run optional site grouping, peak attribution, and site-group weight fitting."""
        fit_dict = self.ctx.fit_ensemble.get_dict()
        shared_ft = fit_dict.get("ft_params")
        shared_rrange = fit_dict.get("rrange")
        fit_s02 = fit_dict["params"]["s02"]["value"]
        fit_e0 = fit_dict["params"]["e0_shift"]["value"]
        fit_kweights = fit_dict.get("kweights")

        groups_node: orm.Dict | None = None
        if self.inputs.run_site_groups.value:
            g_opts = dict(self.inputs.group_params.get_dict())
            g_opts.setdefault("ft_params", shared_ft)
            g_opts.setdefault("rrange", shared_rrange)
            try:
                groups_node = group_ensemble_sites(
                    self.inputs.archive,
                    orm.Dict(g_opts),
                    metadata={"call_link_label": "group_sites"},  # type: ignore[call-arg]
                )
            except Exception as exc:  # noqa: BLE001
                self.report(f"group_sites skipped: {exc}")
            else:
                self.out("site_groups", groups_node)

        if self.inputs.run_attribution.value:
            a_opts = dict(self.inputs.attribution_params.get_dict())
            a_opts.setdefault("ft_params", shared_ft)
            a_opts.setdefault("rrange", shared_rrange)
            if fit_s02 is not None:
                a_opts.setdefault("s02", fit_s02)
            if fit_e0 is not None:
                a_opts.setdefault("e0_shift", fit_e0)
            if "by" not in a_opts:
                has_top_paths = self.inputs.archive.format_version >= 4 and bool(
                    self.inputs.archive.get_top_paths()
                )
                a_opts["by"] = "paths" if has_top_paths else "sites"
            try:
                attr_kwargs: dict[str, t.Any] = {
                    "metadata": {"call_link_label": "peak_attribution"},
                }
                if a_opts["by"] == "site_groups" and groups_node is not None:
                    attr_kwargs["groups"] = groups_node
                attr_node = attribute_ensemble_peaks(
                    self.inputs.archive,
                    orm.Dict(a_opts),
                    **attr_kwargs,
                )
            except Exception as exc:  # noqa: BLE001
                self.report(f"peak_attribution skipped: {exc}")
            else:
                self.out("peak_attribution", attr_node)

        if (
            self.inputs.run_site_weights.value
            and groups_node is not None
            and len(groups_node.get_dict().get("groups", [])) >= 2
        ):
            w_opts: dict[str, t.Any] = {
                "ft_params": shared_ft,
                "rrange": shared_rrange,
            }
            if fit_kweights is not None:
                w_opts["kweights"] = fit_kweights
            if fit_s02 is not None:
                w_opts["s02"] = fit_s02
            if fit_e0 is not None:
                w_opts["e0_shift"] = fit_e0
            try:
                weights_node = fit_site_weights_to_experiment(
                    self.inputs.archive,
                    self.ctx.experiment,
                    groups_node,
                    orm.Dict(w_opts),
                    metadata={"call_link_label": "fit_site_group_weights"},  # type: ignore[call-arg]
                )
            except Exception as exc:  # noqa: BLE001
                self.report(f"fit_site_group_weights skipped: {exc}")
            else:
                self.out("site_group_weights", weights_node)


__all__ = ["ExafsComparisonWorkChain"]
