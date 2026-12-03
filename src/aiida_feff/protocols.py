"""Named calculation protocols for :class:`EnsembleExafsWorkChain`.

A protocol is a reviewed bundle of FEFF cards and cluster radius, selected by
name so an LLM agent, a script, and a GUI build the exact same calculation.
Values come from md-exafs' presets (``md_exafs.feff_input.PRESETS`` via
:meth:`md_exafs.FeffConfig.from_preset`) rather than being restated here.

Fourier-transform settings are not part of a protocol: ``merge_exafs_shards``
always transforms with md-exafs' FT defaults regardless of protocol, so
downstream consumers must read FT parameters off the result archive, never off
the protocol name.
"""

from __future__ import annotations

import dataclasses
import difflib
import importlib.metadata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, cast

from aiida import orm
from aiida.engine import ProcessBuilder
from aiida.engine.processes.ports import InputPort
from md_exafs import FeffConfig
from md_exafs.feff_input import PRESETS

from aiida_feff import __version__ as _aiida_feff_version
from aiida_feff._json import to_json_dict
from aiida_feff.data.parameters import FeffParameters
from aiida_feff.plan import is_integer, reject_negative_indices, resolve_ensemble_plan
from aiida_feff.utils import frame_label

#: FEFF-card fields of :class:`md_exafs.FeffConfig` that a protocol records.
#: ``scf`` is kept even when ``None`` ("no SCF card" is a physics choice).
_CARD_FIELDS = ("control", "print", "s02", "exchange", "nleg", "exafs", "criteria", "scf")

#: Keys in an md-exafs preset file that protocols deliberately omit. Anything
#: else unrecognised fails loudly so upstream additions are never dropped.
_NOT_RECORDED = frozenset(
    {
        "spectrum_type",  # always EXAFS
        "edge",  # caller-supplied
        "delete_tags",  # md-exafs' encoding of scf: null
        "force_recalculate",
        "cleanup_feff_files",
        "parallel",
        "n_workers",
        "rmax_out",
    }
)

_EXPLICIT_BUILDER_ARGS = frozenset({"code", "trajectory", "structures", "metadata"})
_ABSORBER_PARAM_KEYS = frozenset({"edge", "absorbing_atom", "absorbing_atoms"})


@dataclass(frozen=True)
class Protocol:
    """One named calculation protocol (read-only)."""

    name: str
    description: str
    parameters: Mapping[str, Any]
    precompute_potentials: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a strict JSON-serialisable dictionary."""
        return to_json_dict(self)


def _from_md_exafs_preset(preset: str, **changes: Any) -> dict[str, Any]:
    """Read an md-exafs preset into :class:`FeffParameters` fields."""
    cfg = FeffConfig.from_preset(preset)
    if changes:
        cfg = dataclasses.replace(cfg, **changes)

    recorded = {f.name for f in dataclasses.fields(FeffConfig)}
    unknown = set(PRESETS[preset]) - recorded - _NOT_RECORDED
    if unknown:
        raise RuntimeError(
            f"md-exafs preset {preset!r} has field(s) protocols do not record: {sorted(unknown)}"
        )

    params: dict[str, Any] = {"spectrum_type": "EXAFS", "radius": cfg.radius}
    for field in _CARD_FIELDS:
        value = getattr(cfg, field)
        if value is not None or field == "scf":
            params[field] = value
    return params


_PROTOCOLS: tuple[Protocol, ...] = (
    Protocol(
        name="fast",
        description=(
            "4.0 Å cluster (15 atoms for BCC Fe), SCF on. "
            "Lowest cost; for screening, not for final spectra."
        ),
        parameters=MappingProxyType(_from_md_exafs_preset("quick")),
        precompute_potentials=False,
    ),
    Protocol(
        name="moderate",
        description="5.5 Å cluster (59 atoms for BCC Fe), SCF on. Medium cost; the default.",
        parameters=MappingProxyType(_from_md_exafs_preset("publication", radius=5.5)),
        precompute_potentials=False,
    ),
    Protocol(
        name="precise",
        description=(
            "8.0 Å cluster (169 atoms for BCC Fe), SCF on. "
            "Highest cost; cluster size grows roughly as radius cubed."
        ),
        parameters=MappingProxyType(_from_md_exafs_preset("publication")),
        precompute_potentials=False,
    ),
)

#: Protocols by name, cheapest first (read-only).
PROTOCOLS: Mapping[str, Protocol] = MappingProxyType({p.name: p for p in _PROTOCOLS})

DEFAULT_PROTOCOL = "moderate"


def list_protocols() -> list[str]:
    """Return the protocol names, cheapest first."""
    return list(PROTOCOLS)


def get_protocol(name: str) -> Protocol:
    """Return the protocol called *name*, suggesting the closest match on typos."""
    try:
        return PROTOCOLS[name]
    except KeyError:
        close = difflib.get_close_matches(str(name), list(PROTOCOLS), n=1)
        hint = f" Did you mean {close[0]!r}?" if close else ""
        raise ValueError(
            f"Unknown protocol {name!r}.{hint} Available: {list_protocols()}"
        ) from None


def _versions() -> str:
    try:
        md_exafs_version = importlib.metadata.version("md-exafs")
    except importlib.metadata.PackageNotFoundError:
        md_exafs_version = None
    parts = [f"aiida-feff {_aiida_feff_version}"]
    if md_exafs_version is not None:
        parts.append(f"md-exafs {md_exafs_version}")
    return ", ".join(parts)


def _normalise_absorber(absorber: Any) -> tuple[str, Any]:
    if isinstance(absorber, bool):
        raise ValueError(f"absorber must be int, str, or list[int]; got {absorber!r}")
    reject_negative_indices(absorber)
    if is_integer(absorber):
        return "absorbing_atom", int(absorber)
    if isinstance(absorber, list | tuple):
        return "absorbing_atoms", [int(i) for i in absorber]
    return "absorbing_atoms", absorber


def _coerce_for_port(port: InputPort, value: Any) -> Any:
    if isinstance(value, orm.Node):
        return value
    valid_type = port.valid_type
    if valid_type is orm.Float and isinstance(value, int | float) and not isinstance(value, bool):
        return orm.Float(float(value))
    if valid_type is orm.Int and is_integer(value):
        return orm.Int(int(value))
    if valid_type is orm.Dict and isinstance(value, Mapping):
        return orm.Dict(dict=dict(value))
    if (
        valid_type is orm.List
        and isinstance(value, Sequence)
        and not isinstance(value, str | bytes)
    ):
        return orm.List([int(v) if is_integer(v) else v for v in value])
    return orm.to_aiida_type(value)


def build_ensemble_builder(
    workchain_cls: Any,
    code: orm.AbstractCode,
    *,
    trajectory: orm.TrajectoryData | None = None,
    structures: Mapping[str, orm.StructureData] | Sequence[orm.StructureData] | None = None,
    absorber: int | str | Sequence[int],
    edge: str,
    protocol: str = DEFAULT_PROTOCOL,
    overrides: Mapping[str, Any] | None = None,
) -> ProcessBuilder:
    """Build and validate an unstored :class:`EnsembleExafsWorkChain` builder.

    ``overrides`` mirrors the WorkChain's own input namespace directly:
    ``overrides={"parameters": {"radius": 6.0}, "sample_interval": 5,
    "batch_size": 32, "python_code": py, "options": {...}}``.
    """
    proto = get_protocol(protocol)
    absorber_key, absorber_val = _normalise_absorber(absorber)

    spec_inputs = workchain_cls.spec().inputs
    valid_override_keys = set(spec_inputs.keys()) - _EXPLICIT_BUILDER_ARGS
    raw_overrides = dict(overrides) if overrides else {}

    explicit_collision = sorted(set(raw_overrides) & _EXPLICIT_BUILDER_ARGS)
    if explicit_collision:
        raise ValueError(
            f"Override key(s) {explicit_collision} cannot be passed in overrides; "
            "pass them as explicit arguments (or set metadata on the returned builder)."
        )
    unknown_keys = sorted(set(raw_overrides) - valid_override_keys)
    if unknown_keys:
        raise ValueError(
            f"Unknown override key(s) {unknown_keys}. Valid keys: {sorted(valid_override_keys)}."
        )

    param_overrides_raw = raw_overrides.pop("parameters", None)
    if param_overrides_raw is None:
        param_overrides: dict[str, Any] = {}
    elif isinstance(param_overrides_raw, Mapping):
        param_overrides = dict(param_overrides_raw)
    else:
        raise ValueError(
            f"overrides['parameters'] must be a mapping of FeffParameters fields, "
            f"got {type(param_overrides_raw).__name__}."
        )

    banned_params = sorted(set(param_overrides) & _ABSORBER_PARAM_KEYS)
    if banned_params:
        raise ValueError(
            f"Parameter override(s) {banned_params} must be passed as keyword arguments "
            "(edge=, absorber=), not in overrides['parameters']."
        )

    if (trajectory is None) == (structures is None):
        raise ValueError("Supply exactly one of 'trajectory' or 'structures'.")
    active_overrides = {k for k, v in raw_overrides.items() if v is not None}
    if structures is not None and ({"step_ids", "sample_interval"} & active_overrides):
        raise ValueError(
            "'step_ids' and 'sample_interval' apply to a 'trajectory' only; "
            "they cannot be combined with 'structures'."
        )

    fparams = {
        **proto.parameters,
        **param_overrides,
        "edge": edge,
        absorber_key: absorber_val,
    }
    parameters = FeffParameters(dict=fparams)

    builder: Any = workchain_cls.get_builder()
    builder.code = code
    builder.parameters = parameters
    builder.precompute_potentials = orm.Bool(proto.precompute_potentials)

    if trajectory is not None:
        builder.trajectory = trajectory
    else:
        assert structures is not None
        items = (
            dict(structures)
            if isinstance(structures, Mapping)
            else {frame_label(i): s for i, s in enumerate(structures)}
        )
        if not items:
            raise ValueError("'structures' must contain at least one StructureData.")
        for label, structure in items.items():
            builder.structures[label] = structure

    for key, value in raw_overrides.items():
        if value is None:
            continue
        port = spec_inputs[key]
        builder[key] = _coerce_for_port(port, value) if isinstance(port, InputPort) else value

    _plan, errors, _warnings = resolve_ensemble_plan(builder, spec_inputs=spec_inputs)
    if errors:
        raise ValueError("; ".join(issue.message for issue in errors))

    described = sorted(
        [f"parameters.{k}" for k in param_overrides]
        + [k for k, v in raw_overrides.items() if v is not None]
    )
    builder.metadata.label = f"exafs-{proto.name}"
    builder.metadata.description = (
        f"EXAFS ensemble, protocol {proto.name!r}: {proto.description} "
        f"Overrides: {', '.join(described) if described else 'none'}. "
        f"Versions: {_versions()}."
    )
    return cast(ProcessBuilder, builder)


def get_builder_from_protocol(
    code: orm.AbstractCode,
    *,
    trajectory: orm.TrajectoryData | None = None,
    structures: Mapping[str, orm.StructureData] | Sequence[orm.StructureData] | None = None,
    absorber: int | str | Sequence[int],
    edge: str,
    protocol: str = DEFAULT_PROTOCOL,
    overrides: Mapping[str, Any] | None = None,
) -> ProcessBuilder:
    """Convenience wrapper around :meth:`EnsembleExafsWorkChain.get_builder_from_protocol`."""
    from aiida_feff.workflows.ensemble import EnsembleExafsWorkChain

    return EnsembleExafsWorkChain.get_builder_from_protocol(
        code,
        trajectory=trajectory,
        structures=structures,
        absorber=absorber,
        edge=edge,
        protocol=protocol,
        overrides=overrides,
    )


__all__ = [
    "DEFAULT_PROTOCOL",
    "PROTOCOLS",
    "Protocol",
    "get_builder_from_protocol",
    "get_protocol",
    "list_protocols",
]
