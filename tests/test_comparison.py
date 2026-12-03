"""Experimental comparison: Fit A, site grouping, attribution, Fit B and their workchains.

Archives are built from known analytic spectra, so each assertion has a known
right answer: an experiment made by scaling the archive's own χ(k) by
``S0² = 0.8`` and ``ΔE0 = 2.5 eV`` must be fitted back to exactly those numbers.
"""

from __future__ import annotations

import json
import shutil
import stat
import sys

import h5py
import numpy as np
import pytest
from aiida import orm
from aiida.engine import run_get_node
from aiida.plugins import WorkflowFactory
from md_exafs.execution import DEFAULT_K_GRID as K
from md_exafs.experimental import scaled_chi_arrays
from md_exafs.hdf5 import BatchShardWriter
from md_exafs.paths import parse_files_dat, path_chi, read_feff_path_dat

from aiida_feff.calcfunctions.archive import merge_exafs_shards
from aiida_feff.calcfunctions.comparison import (
    attribute_ensemble_peaks,
    average_trajectory_structure,
    fit_ensemble_to_experiment,
    fit_site_weights_to_experiment,
    fit_static_to_experiment,
    group_ensemble_sites,
    score_external_spectrum,
)
from aiida_feff.data.archive import ExafsArchiveData
from aiida_feff.data.parameters import FeffParameters
from aiida_feff.data.xasdata import XasData
from aiida_feff.summary import summarise_comparison
from aiida_feff.versions import VERSIONS_ATTR
from aiida_feff.workflows.comparison import ExafsComparisonWorkChain
from aiida_feff.workflows.fit_static import StaticFitWorkChain
from tests.conftest import FIXTURE_DIR
from tests.test_ensemble_run import FAKE_FEFF

R1, R2 = 2.0, 2.5
RADIUS = 5.5
TI_O_FILES = [FIXTURE_DIR / f"feff{i:04d}.dat" for i in range(1, 7)]
OPTIONS = {"resources": {"num_machines": 1}, "max_wallclock_seconds": 120, "withmpi": False}

pytestmark = pytest.mark.usefixtures("aiida_profile_clean")


def shell_chi(r, sigma2=0.005):
    return np.sin(2 * K * r) * np.exp(-2 * sigma2 * K**2) / (K * r**2)


def xas(k, chi):
    out = XasData()
    out.set_chi(k, chi)
    return out


def feff_paths(files, frame=0, site=0):
    meta = parse_files_dat(FIXTURE_DIR)
    return [read_feff_path_dat(f, meta, frame, site) for f in files]


def make_shard(tmp_path, chis, paths=None, absorber="Fe"):
    """Write ``{(frame, site): χ(k)}`` (and optional raw FEFF paths) as a batch shard."""
    shard = tmp_path / "shard.h5"
    with BatchShardWriter(shard, k_grid=K) as writer:
        for (frame, site), chi in chis.items():
            task_paths = paths(frame, site) if paths else None
            writer.add_task_result(frame, site, absorber, chi, paths=task_paths)
    return ExafsArchiveData(file=str(shard))


def make_archive(tmp_path, chis, paths=None):
    """Merge a shard into a v4 ensemble archive of radius RADIUS."""
    return merge_exafs_shards(radius=orm.Float(RADIUS), shard_0=make_shard(tmp_path, chis, paths))


@pytest.fixture()
def two_site(tmp_path):
    """Two frames × two sites; shells at R1 and R2, each jittered by ±0.005 Å per frame."""
    chis = {
        (f, s): shell_chi(r + (-1) ** f * 0.005) for f in (0, 1) for s, r in enumerate((R1, R2))
    }
    return make_archive(tmp_path, chis, paths=lambda f, s: feff_paths(TI_O_FILES[:1], f, s))


def as_nodes(inputs):
    """Wrap plain-dict parameter inputs (parametrize runs before a profile is loaded)."""
    return {k: orm.Dict(v) if isinstance(v, dict) else v for k, v in inputs.items()}


def site_average(archive, site):
    return archive.to_site_xas_data(site).get_array("chi_k")


class TestArchivePlumbing:
    def test_merge_writes_v4_with_radius_ft_params_and_top_paths(self, two_site):
        assert two_site.format_version == 4
        assert two_site.radius == RADIUS
        assert two_site.base.attributes.get("radius") == RADIUS
        assert {"kmin", "kmax", "kweight"} <= set(two_site.fourier_params)
        assert two_site.is_ensemble
        assert two_site.n_tasks == 4
        top = two_site.get_top_paths()
        assert top
        assert top[0]["r_eff"] == pytest.approx(1.859, abs=0.01)  # feff0001.dat Ti-O


class TestFitA:
    def test_recovers_s02_and_e0_of_a_scaled_copy(self, two_site):
        grand = two_site.to_xas_data().get_array("chi_k")
        experiment = xas(*scaled_chi_arrays(K, grand, s02=0.8, e0_shift=2.5))

        out = fit_ensemble_to_experiment(two_site, experiment)

        fit = out.get_dict()
        assert fit["params"]["s02"]["value"] == pytest.approx(0.8, abs=0.05)
        assert fit["params"]["e0_shift"]["value"] == pytest.approx(2.5, abs=0.5)
        assert fit["rfactor"] < 0.01
        assert VERSIONS_ATTR in out.base.attributes.all

    def test_unknown_parameter_key_is_an_error(self, two_site):
        experiment = xas(K, two_site.to_xas_data().get_array("chi_k"))

        with pytest.raises(ValueError, match="Unknown fit_ensemble parameter"):
            fit_ensemble_to_experiment(two_site, experiment, orm.Dict({"s02_start": 1.0}))


class TestSiteGroupsAndAttribution:
    def test_distinct_shells_form_two_groups(self, two_site):
        groups = group_ensemble_sites(two_site).get_dict()

        assert groups["n_groups"] == 2
        assert sorted(g["site_indices"] for g in groups["groups"]) == [[0], [1]]
        assert sum(g["weight"] for g in groups["groups"]) == pytest.approx(1.0)

    def test_fitted_weights_recover_a_75_25_mixture(self, two_site):
        groups = group_ensemble_sites(two_site)
        mix = 0.75 * site_average(two_site, 0) + 0.25 * site_average(two_site, 1)

        out = fit_site_weights_to_experiment(
            two_site, xas(K, mix), groups, orm.Dict({"s02": 1.0, "e0_shift": 0.0})
        ).get_dict()

        fitted = {w["site_indices"][0]: w["fitted_weight"] for w in out["weights"]}
        assert fitted[0] == pytest.approx(0.75, abs=0.03)
        assert fitted[1] == pytest.approx(0.25, abs=0.03)
        assert out["rfactor_fit"] < out["rfactor_md"]

    @pytest.mark.parametrize("by", ["site_groups", "paths"])
    def test_peak_shares_and_unassigned_sum_to_one(self, two_site, by):
        groups = group_ensemble_sites(two_site) if by == "site_groups" else None

        out = attribute_ensemble_peaks(two_site, orm.Dict({"by": by}), groups=groups).get_dict()

        assert out["decomposition"] == by
        assert out["peaks"]
        for peak in out["peaks"]:
            parts = [
                *peak["shares"],
                peak["unassigned"],
                *([peak["remainder"]] if "remainder" in peak else []),
            ]
            assert sum(p["projection"] for p in parts) == pytest.approx(1.0, abs=1e-6)


class TestScoreExternalSpectrum:
    def test_identical_spectra_score_zero_and_shifted_do_not(self):
        chi = shell_chi(R1)
        params = orm.Dict({"rrange": [1.0, 3.0]})

        same = score_external_spectrum(xas(K, chi), xas(K, chi), params).get_dict()
        shifted = score_external_spectrum(xas(K, chi), xas(K, shell_chi(R1 + 0.05)), params)

        assert same["rfactor"] == pytest.approx(0.0, abs=1e-9)
        assert shifted.get_dict()["rfactor"] > 0.01


class TestAverageTrajectoryStructure:
    def test_recovers_the_mean_positions(self):
        eq = np.array([[0.0, 0.0, 0.0], [1.9, 0.0, 0.0], [0.0, 1.9, 0.0]])
        disp = np.random.default_rng(1).normal(scale=0.05, size=(5, 3, 3))
        disp -= disp.mean(axis=0)  # exactly zero-mean over the frames
        traj = orm.TrajectoryData()
        traj.set_array("positions", eq + disp)
        traj.set_array("cells", np.tile(np.eye(3) * 12.0, (5, 1, 1)))
        traj.set_array("steps", np.arange(5))
        traj.base.attributes.set("symbols", ["Ti", "O", "O"])

        out = average_trajectory_structure(traj)

        np.testing.assert_allclose([s.position for s in out.sites], eq, atol=1e-9)
        assert out.base.attributes.get("n_frames_averaged") == 5


SIGMA_DISP = 0.05
SIGMA2 = 2 * SIGMA_DISP**2
R_TI_O = float(np.mean([p.r_eff for p in feff_paths(TI_O_FILES)]))


def octahedron_trajectory(n_frames=200, seed=0):
    """Ti at the origin, six O at ±R_TI_O along the axes, Gaussian thermal noise."""
    eq = np.vstack([np.zeros(3), np.vstack([np.eye(3), -np.eye(3)]) * R_TI_O])
    positions = eq + np.random.default_rng(seed).normal(scale=SIGMA_DISP, size=(n_frames, 7, 3))
    traj = orm.TrajectoryData()
    traj.set_array("positions", positions)
    traj.set_array("cells", np.tile(np.eye(3) * 12.0, (n_frames, 1, 1)))
    traj.set_array("steps", np.arange(n_frames))
    traj.base.attributes.set("symbols", ["Ti"] + ["O"] * 6)
    return traj.store()


def ti_o_chi(s02=1.0, sigma2=0.0):
    return sum(
        path_chi(p.k, p.feff_data, p.r_eff, p.degeneracy, K, sigma2=sigma2, s02=s02)
        for p in feff_paths(TI_O_FILES)
    )


def with_raw_paths(archive, paths, tmp_path):
    """Copy ``archive`` and add the raw FEFF paths under ``/paths``, the layout md-exafs reads.

    A merged ensemble archive keeps only ``/top_paths``; Fit B needs the raw
    per-path scattering factors, so they are added alongside the averages.
    """
    target = tmp_path / "static_with_paths.h5"
    shutil.copy(archive._cached_path(), target)
    with h5py.File(target, "a") as f:
        grp = f.create_group("paths")
        grp.create_dataset("k_grid_params", data=paths[0].k)
        grp.create_dataset("feff_data", data=np.stack([p.feff_data for p in paths]))
        for name, dtype in (("r_eff", float), ("nlegs", int), ("degeneracy", float)):
            grp.create_dataset(name, data=np.array([getattr(p, name) for p in paths], dtype=dtype))
        grp.create_dataset("cw_ratio", data=[p.cw_ratio for p in paths])
        grp.create_dataset("scatterer", data=[p.scatterer for p in paths])
    return ExafsArchiveData(file=str(target))


class TestFitStatic:
    def test_recovers_s02_and_reports_fit_a_b0_fit_b(self, tmp_path):
        static = with_raw_paths(
            make_archive(tmp_path / "static", {(0, 0): ti_o_chi()}),
            feff_paths(TI_O_FILES),
            tmp_path,
        )
        ensemble = make_archive(tmp_path / "ens", {(0, 0): ti_o_chi(sigma2=SIGMA2)})
        experiment = xas(K, ti_o_chi(s02=0.85, sigma2=SIGMA2))

        out = fit_static_to_experiment(
            static, octahedron_trajectory(), experiment, ensemble_archive=ensemble
        )

        fit = out.get_dict()
        assert fit["fit_type"] == "static"
        assert fit["success"]
        assert fit["params"]["s02"]["value"] == pytest.approx(0.85, abs=0.05)
        assert fit["rfactor"] < 0.01
        assert VERSIONS_ATTR in out.base.attributes.all
        comparison = fit["comparison"]
        assert set(comparison) == {"fit_a", "b0", "fit_b"}
        # B0 is Fit A's S0^2 and ΔE0 on the static paths with no refinement of the rest.
        assert comparison["fit_a"]["params"]["s02"] == pytest.approx(0.85, abs=0.05)
        assert comparison["b0"]["params"]["s02"] == comparison["fit_a"]["params"]["s02"]
        assert comparison["fit_b"]["rfactor"] <= comparison["b0"]["rfactor"]

    def test_empty_path_set_is_refused(self, tmp_path):
        no_paths = make_archive(tmp_path, {(0, 0): ti_o_chi()})

        with pytest.raises(ValueError, match="No raw scattering paths"):
            fit_static_to_experiment(no_paths, octahedron_trajectory(5), xas(K, ti_o_chi()))


class TestComparisonWorkChain:
    @pytest.fixture(params=["xas", "file"])
    def experiment_inputs(self, request, two_site, tmp_path):
        grand = two_site.to_xas_data().get_array("chi_k")
        k, chi = scaled_chi_arrays(K, grand, s02=0.8, e0_shift=2.5)
        if request.param == "xas":
            return {"experiment": xas(k, chi)}
        path = tmp_path / "experiment.chi"
        path.write_text(
            "# k chi\n" + "\n".join(f"{a:.8f} {b:.10e}" for a, b in zip(k, chi, strict=True))
        )
        return {
            "experiment_file": orm.SinglefileData(file=str(path)),
            "import_params": orm.Dict({"labels": ["k", "chi"], "autobk": False}),
        }

    def test_is_registered(self):
        assert WorkflowFactory("feff.compare") is ExafsComparisonWorkChain

    @pytest.mark.parametrize(
        ("extra", "message"),
        [
            ({}, "exactly one of"),
            ({"experiment": 1, "experiment_file": 1}, "exactly one of"),
            ({"experiment": 1, "import_params": {"autobk": False}}, "import_params"),
            ({"experiment": 1, "fit_params": {"bogus": 1}}, "Unknown fit_params"),
            ({"experiment": 1, "archive": "shard"}, "not a batch shard"),
        ],
    )
    def test_validator_rejects_bad_inputs(self, tmp_path, extra, message):
        inputs = as_nodes(extra)
        if inputs.get("archive") == "shard":
            inputs["archive"] = make_shard(tmp_path, {(0, 0): shell_chi(R1)}).store()

        error = ExafsComparisonWorkChain.spec().inputs.validator(inputs, None)

        assert message in error

    def test_end_to_end_with_each_experiment_source(self, two_site, experiment_inputs):
        results, node = run_get_node(
            ExafsComparisonWorkChain, archive=two_site, **experiment_inputs
        )

        assert node.is_finished_ok, node.exit_message
        assert {"experiment", "fit_ensemble", "site_groups", "peak_attribution"} <= set(results)
        assert "site_group_weights" in results
        assert results["fit_ensemble"]["params"]["s02"]["value"] == pytest.approx(0.8, abs=0.05)

        summary = summarise_comparison(node)
        payload = json.loads(json.dumps(summary.to_dict(), allow_nan=False))
        assert payload["status"] == "finished"
        assert payload["fit"]["rfactor"] < 0.01
        assert not {"experiment", "theory"} & set(payload["fit"])
        assert payload["site_groups"]["n_groups"] == 2
        assert payload["peaks"]
        assert payload["artifacts"]["fit_ensemble"]["uuid"] == results["fit_ensemble"].uuid

    def test_skipped_optional_step_surfaces_in_summary_warnings(self, two_site):
        grand = two_site.to_xas_data().get_array("chi_k")
        k, chi = scaled_chi_arrays(K, grand, s02=0.8, e0_shift=2.5)
        results, node = run_get_node(
            ExafsComparisonWorkChain,
            archive=two_site,
            experiment=xas(k, chi),
            attribution_params=orm.Dict({"by": "invalid_mode"}),
        )

        assert node.is_finished_ok, node.exit_message
        assert "fit_ensemble" in results
        assert "peak_attribution" not in results
        summary = summarise_comparison(node)
        assert summary.peaks == ()
        assert any("peak_attribution" in w and "skipped" in w for w in summary.warnings)


@pytest.fixture()
def static_feff_code(tmp_path, aiida_localhost):
    """A FEFF stand-in that also drops the six real Ti-O ``feffNNNN.dat`` paths in place."""
    paths_dir = tmp_path / "ti_o_paths"
    paths_dir.mkdir()
    for f in TI_O_FILES:
        shutil.copy(f, paths_dir / f.name)
    files_dat = (FIXTURE_DIR / "files.dat").read_text().splitlines()
    n_header = next(i for i, line in enumerate(files_dat) if "amp ratio" in line) + 1
    (paths_dir / "files.dat").write_text("\n".join(files_dat[: n_header + 6]) + "\n")

    script = tmp_path / "feff.sh"
    script.write_text(FAKE_FEFF + f"cp {paths_dir}/* .\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return orm.InstalledCode(
        label="static-feff", computer=aiida_localhost, filepath_executable=str(script)
    ).store()


class TestStaticFitWorkChain:
    def test_is_registered(self):
        assert WorkflowFactory("feff.fit_static") is StaticFitWorkChain

    @pytest.mark.parametrize(
        ("extra", "message"),
        [
            ({}, "exactly one of"),
            ({"experiment": 1, "experiment_file": 1}, "exactly one of"),
            ({"experiment": 1, "fit_params": {"bogus": 1}}, "Unknown fit_params"),
        ],
    )
    def test_validator_rejects_bad_inputs(self, extra, message):
        assert message in StaticFitWorkChain.spec().inputs.validator(as_nodes(extra), None)

    def test_end_to_end(self, static_feff_code, aiida_localhost):
        python_code = orm.InstalledCode(
            label="python", computer=aiida_localhost, filepath_executable=sys.executable
        ).store()

        results, node = run_get_node(
            StaticFitWorkChain,
            code=static_feff_code,
            python_code=python_code,
            trajectory=octahedron_trajectory(20),
            parameters=FeffParameters(dict={"edge": "K", "radius": RADIUS, "absorbing_atom": 0}),
            experiment=xas(K, ti_o_chi(s02=0.85, sigma2=SIGMA2)),
            options=orm.Dict(OPTIONS),
        )

        assert node.is_finished_ok, node.exit_message
        assert {
            "experiment",
            "static_structure",
            "static_archive",
            "static_paths",
            "fit_static",
        } <= set(results)
        assert results["fit_static"]["params"]["s02"]["value"] == pytest.approx(0.85, abs=0.1)
        payload = summarise_comparison(node).to_dict()
        assert payload["fit"]["fit_type"] == "static"
        assert payload["artifacts"]["static_paths"]["uuid"] == results["static_paths"].uuid
        json.dumps(payload, allow_nan=False)
