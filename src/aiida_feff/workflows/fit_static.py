"""Daemon-submittable WorkChain for Fit B (static FEFF paths + MD thermal σ²).

Reuses :class:`~aiida_feff.workflows.ensemble.EnsembleExafsWorkChain` on a
single static structure (with ``path_cw_threshold = 0.0`` and lowered FEFF
path criteria ``"1.0 0.5"``) so static FEFF execution inherits all of AiiDA's
remote-computer submission, scheduler options, and provenance without
duplicating any FEFF-running logic.
"""

from __future__ import annotations

import typing as t
from types import MappingProxyType

from aiida import orm
from aiida.engine import ToContext, WorkChain
from md_exafs.fit_static import STATIC_CRITERIA

from aiida_feff.calcfunctions.comparison import (
    FIT_STATIC_KEYS,
    average_trajectory_structure,
    fit_static_to_experiment,
    validate_param_keys,
)
from aiida_feff.calcfunctions.experimental import _VALID_IMPORT_KEYS, import_experimental_spectrum
from aiida_feff.data.archive import ExafsArchiveData
from aiida_feff.data.parameters import FeffParameters
from aiida_feff.data.pathcontributions import PathContributionsData
from aiida_feff.data.xasdata import XasData
from aiida_feff.remediation import ExitCodeGuidance
from aiida_feff.workflows.ensemble import EnsembleExafsWorkChain


class StaticFitWorkChain(WorkChain):
    """Run Fit B: static-structure FEFF paths pooled and fitted with MD σ²."""

    EXIT_CODE_GUIDANCE = MappingProxyType(
        {
            300: ExitCodeGuidance(
                cause="Importing the experimental spectrum failed.",
                remedy=(
                    "Check import_params and verify the uploaded file is readable by "
                    "md_exafs.experimental.read_experimental_spectrum."
                ),
            ),
            301: ExitCodeGuidance(
                cause="Static FEFF calculation failed to produce a usable archive with paths.",
                remedy=(
                    "Inspect the failed static_ensemble child process and its FeffCalculation "
                    "children; ensure python_code is configured so path aggregation runs."
                ),
            ),
            302: ExitCodeGuidance(
                cause="Static-path pooling or feffit refinement failed.",
                remedy=(
                    "Check the process report for the error (e.g. too many varied parameters "
                    "for n_idp, or no pooled paths matching MD groups)."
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

        for key, valid_keys in (
            ("import_params", _VALID_IMPORT_KEYS),
            ("fit_params", FIT_STATIC_KEYS),
        ):
            if key in value:
                try:
                    validate_param_keys(value[key].get_dict(), valid_keys, key)
                except ValueError as exc:
                    return str(exc)

        if "ensemble_archive" in value and not value["ensemble_archive"].is_ensemble:
            return "'ensemble_archive' must be a consolidated ensemble archive."
        return None

    @classmethod
    def define(cls, spec) -> None:
        """Define inputs, outputs, exit codes and outline."""
        super().define(spec)

        spec.input("code", valid_type=orm.AbstractCode, help="FEFF executable.")
        spec.input(
            "python_code",
            valid_type=orm.AbstractCode,
            help="Remote Python interpreter required to store all static scattering paths.",
        )
        spec.input(
            "trajectory",
            valid_type=orm.TrajectoryData,
            help="MD trajectory used for thermal MSRD (and default averaged static structure).",
        )
        spec.input(
            "parameters",
            valid_type=FeffParameters,
            help="FEFF parameters (edge, radius, absorber, ...); criteria is set to '1.0 0.5'.",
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
            help="Raw experimental file to import via Larch.",
        )
        spec.input(
            "import_params",
            valid_type=orm.Dict,
            default=lambda: orm.Dict({}),
            help="Optional import options (group, autobk, labels, kind) for experiment_file.",
        )
        spec.input(
            "static_structure",
            valid_type=orm.StructureData,
            required=False,
            help=(
                "Static reference structure (e.g. crystal or relaxed geometry). When omitted, "
                "computed as the trajectory average via average_trajectory_structure."
            ),
        )
        spec.input(
            "ensemble_archive",
            valid_type=ExafsArchiveData,
            required=False,
            help="Optional MD ensemble archive for side-by-side Fit A / B0 / Fit B comparison.",
        )
        spec.input(
            "fit_params",
            valid_type=orm.Dict,
            default=lambda: orm.Dict({}),
            help=(
                "Parameters for fit_static_to_experiment "
                "(sigma2, deltar_mode, ft_params, rrange, ...)."
            ),
        )
        spec.input(
            "options",
            valid_type=orm.Dict,
            required=False,
            help="Scheduler options forwarded to the single-structure EnsembleExafsWorkChain.",
        )
        spec.input("step_ids", valid_type=orm.List, required=False)
        spec.input("sample_interval", valid_type=orm.Int, default=lambda: orm.Int(1))

        spec.output("experiment", valid_type=XasData)
        spec.output("static_structure", valid_type=orm.StructureData)
        spec.output("static_archive", valid_type=ExafsArchiveData)
        spec.output("static_paths", valid_type=PathContributionsData)
        spec.output("fit_static", valid_type=orm.Dict)

        spec.exit_code(
            300, "ERROR_EXPERIMENT_IMPORT_FAILED", message="Experimental import failed: {reason}."
        )
        spec.exit_code(
            301,
            "ERROR_STATIC_FEFF_FAILED",
            message="Static-structure EnsembleExafsWorkChain failed (exit {exit_status}).",
        )
        spec.exit_code(302, "ERROR_FIT_FAILED", message="Fit B refinement failed: {reason}.")

        spec.inputs.validator = cls._validate_inputs

        step: t.Any = cls
        spec.outline(
            step.prepare_static_run,
            step.run_static_fit,
        )

    def _static_feff_parameters(self) -> FeffParameters:
        d = self.inputs.parameters.get_dict()
        d["criteria"] = STATIC_CRITERIA
        control = d.get("control")
        if control is not None and str(control).split()[:1] == ["0"]:
            d["control"] = "1 1 1 1 1 1"
        return FeffParameters(dict=d)

    def prepare_static_run(self):
        """Prepare experiment and static structure, then submit single-structure FEFF."""
        if "experiment" in self.inputs:
            self.ctx.experiment = self.inputs.experiment
            self.out("experiment", self.inputs.experiment)
        else:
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

        if "static_structure" in self.inputs:
            static_struct = self.inputs.static_structure
        else:
            avg_opts: dict[str, t.Any] = {"sample_interval": int(self.inputs.sample_interval.value)}
            if "step_ids" in self.inputs:
                avg_opts["step_ids"] = self.inputs.step_ids.get_list()
            static_struct = average_trajectory_structure(
                self.inputs.trajectory,
                orm.Dict(avg_opts),
                metadata={"call_link_label": "average_trajectory_structure"},  # type: ignore[call-arg]
            )
        self.ctx.static_structure = static_struct
        self.out("static_structure", static_struct)

        wc_inputs: dict[str, t.Any] = {
            "code": self.inputs.code,
            "python_code": self.inputs.python_code,
            "structures": {"frame_0000": static_struct},
            "parameters": self._static_feff_parameters(),
            "path_cw_threshold": orm.Float(0.0),
            "precompute_potentials": orm.Bool(False),
            "metadata": {"label": "static-feff-paths", "call_link_label": "static_ensemble"},
        }
        if "options" in self.inputs:
            wc_inputs["options"] = self.inputs.options

        future = self.submit(EnsembleExafsWorkChain, **wc_inputs)
        self.report(f"Submitted single-structure static FEFF workchain → {future.pk}")
        return ToContext(static_ensemble=future)

    def run_static_fit(self):
        """Run Fit B on the completed static archive, paths, and MD trajectory."""
        static_wc = self.ctx.static_ensemble
        if (
            not static_wc.is_finished_ok
            or "archive" not in static_wc.outputs
            or "path_contributions" not in static_wc.outputs
        ):
            return self.exit_codes.ERROR_STATIC_FEFF_FAILED.format(
                exit_status=static_wc.exit_status
            )

        static_archive = static_wc.outputs.archive
        static_paths = static_wc.outputs.path_contributions
        self.out("static_archive", static_archive)
        self.out("static_paths", static_paths)

        params_d = self.inputs.parameters.get_dict()
        fit_opts = dict(self.inputs.fit_params.get_dict())
        fit_opts.setdefault("radius", float(self.inputs.parameters.radius))
        if "exclude_hydrogen" not in fit_opts and "exclude_hydrogen" in params_d:
            fit_opts["exclude_hydrogen"] = bool(params_d["exclude_hydrogen"])
        if "absorber" not in fit_opts and "sites" not in fit_opts:
            if "absorbing_atoms" in params_d:
                fit_opts["absorber"] = params_d["absorbing_atoms"]
            elif "absorbing_atom" in params_d:
                fit_opts["absorber"] = params_d["absorbing_atom"]
        if "step_ids" in self.inputs and "step_ids" not in fit_opts:
            fit_opts["step_ids"] = self.inputs.step_ids.get_list()
        if "sample_interval" not in fit_opts:
            fit_opts["sample_interval"] = int(self.inputs.sample_interval.value)

        kwargs: dict[str, t.Any] = {
            "static_paths": static_paths,
            "metadata": {"call_link_label": "fit_static"},
        }
        if "ensemble_archive" in self.inputs:
            kwargs["ensemble_archive"] = self.inputs.ensemble_archive

        try:
            fit_node = fit_static_to_experiment(
                static_archive,
                self.inputs.trajectory,
                self.ctx.experiment,
                orm.Dict(fit_opts),
                **kwargs,
            )
        except Exception as exc:  # noqa: BLE001
            self.report(f"fit_static failed: {exc}")
            return self.exit_codes.ERROR_FIT_FAILED.format(reason=str(exc))

        self.out("fit_static", fit_node)
        return None


__all__ = ["StaticFitWorkChain"]
