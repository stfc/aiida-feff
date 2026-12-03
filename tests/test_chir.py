"""The stored χ(R): calcfunction defaults, the daemon-submittable wrapper, and why it exists."""

from __future__ import annotations

import numpy as np
import pytest
from aiida import orm
from aiida.engine import run_get_node
from aiida.manage import get_manager
from md_exafs.spectra import FT_DEFAULTS

from aiida_feff.calcfunctions.larch import chi_k_to_r, xftf_arrays
from aiida_feff.workflows.chir import ChirWorkChain

ARRAYS = ("r", "chir_mag", "chir_re", "chir_im")


@pytest.mark.usefixtures("aiida_profile")
class TestChiKToR:
    def test_default_parameters_are_md_exafs_defaults(self, generate_xas_data):
        xas = generate_xas_data()
        result = chi_k_to_r(xas, orm.Dict({}))

        assert result.base.attributes.get("fourier_params") == dict(FT_DEFAULTS)
        assert set(ARRAYS) <= set(result.get_arraynames())
        shapes = {result.get_array(name).shape for name in ARRAYS}
        assert len(shapes) == 1
        expected = xftf_arrays(xas.get_array("k"), xas.get_array("chi_k"), None)
        for name in ARRAYS:
            np.testing.assert_allclose(result.get_array(name), expected[name])

    def test_non_default_parameters_are_recorded_and_change_the_result(self, generate_xas_data):
        xas = generate_xas_data()
        default = chi_k_to_r(xas, orm.Dict({}))
        custom = chi_k_to_r(
            xas, orm.Dict({"kmin": 2.0, "kmax": 12.0, "kweight": 3, "window": "hanning"})
        )

        recorded = custom.base.attributes.get("fourier_params")
        assert recorded == {
            **FT_DEFAULTS,
            "kmin": 2.0,
            "kmax": 12.0,
            "kweight": 3,
            "window": "hanning",
        }
        assert not np.allclose(custom.get_array("chir_mag"), default.get_array("chir_mag"))

    def test_unknown_parameter_is_rejected(self, generate_xas_data):
        with pytest.raises(ValueError, match="kweights"):
            chi_k_to_r(generate_xas_data(), orm.Dict({"kweights": 2}))


@pytest.mark.usefixtures("aiida_profile")
class TestChirWorkChain:
    def test_defaults_when_no_parameters_are_given(self, generate_xas_data):
        xas = generate_xas_data().store()
        results, node = run_get_node(ChirWorkChain, xas_data=xas)

        assert node.is_finished_ok
        assert results["chir"].base.attributes.get("fourier_params") == dict(FT_DEFAULTS)
        assert results["chir"].creator.process_label == "chi_k_to_r"
        assert results["chir"].creator.inputs.xas_data.uuid == xas.uuid

    def test_parameters_reach_the_transform(self, generate_xas_data):
        xas = generate_xas_data().store()
        params = {"kmin": 2.5, "kmax": 11.0, "kweight": 1}
        results, node = run_get_node(ChirWorkChain, xas_data=xas, ft_params=orm.Dict(params))

        assert node.is_finished_ok
        assert results["chir"].base.attributes.get("fourier_params") == {**FT_DEFAULTS, **params}

    def test_unknown_parameter_is_rejected_before_it_runs(self, generate_xas_data):
        xas = generate_xas_data().store()
        with pytest.raises(ValueError, match="kweights"):
            run_get_node(ChirWorkChain, xas_data=xas, ft_params=orm.Dict({"kweights": 2}))

    def test_is_registered_as_an_entry_point(self):
        from aiida.plugins import WorkflowFactory

        assert WorkflowFactory("feff.chir") is ChirWorkChain


@pytest.mark.usefixtures("aiida_profile")
class TestProcessFunctionsCannotBeSubmitted:
    """aiida-core refuses to submit a process function, which is why ChirWorkChain exists."""

    def test_runner_submit_refuses_a_calcfunction(self, generate_xas_data):
        xas = generate_xas_data().store()
        runner = get_manager().get_runner()
        with pytest.raises(AssertionError, match="Cannot submit a process function"):
            runner.submit(chi_k_to_r, xas_data=xas, ft_params=orm.Dict({}))

    def test_function_process_refuses_persistence(self):
        with pytest.raises(RuntimeError, match="Cannot persist a function process"):
            chi_k_to_r.process_class(enable_persistence=True)
