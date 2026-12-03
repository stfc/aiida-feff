---
name: aiida-feff-exp-comparison
description: Run a provenance-tracked MD-EXAFS experimental comparison workflow in AiiDA using aiida-feff — protocol builder and preflight checks, format-4 ensemble archive (feff.ensemble), Fit A alignment, site grouping, signed peak attribution and site-population reweighting (feff.compare), and Fit B static FEFF + MD σ² refinement (feff.fit_static). Use when running EXAFS ensembles against experimental spectra inside AiiDA or diagnosing and summarising aiida-feff workchain nodes.
---

# aiida-feff Experimental Comparison Workflow

End-to-end, provenance-tracked EXAFS workflow in AiiDA from an MD `TrajectoryData` and experimental spectrum (`SinglefileData` or `XasData`) to Fit A, peak attribution, site-group weights, and Fit B.

## Core Rules

- Never silently guess `absorber`, `edge`, or `radius`. Confirm `preflight(builder).plan` (frames, sites, `n_feff_runs`, `atoms_per_cluster`, `defaults_used`) and any warnings (especially `periodic_image_cluster` and `large_fanout`) with the user before submitting.
- Never scale or shift the experimental spectrum. S₀² and ΔE₀ apply only to the simulation (Larch sign convention: `k' = sqrt(k² + ΔE₀ / (ħ²/2m))`; negative ΔE₀ drops the lowest-k points).
- Never report numbers from prose; read them from `summarise(node)` / `summarise_comparison(node)` (or `verdi data feff summarise <PK> --json`) and cite node PKs/UUIDs.
- Keep fit windows inside `rmax_valid = radius - 0.5` Å.

## Steps

### 1. Build and preflight the ensemble run (`feff.ensemble`)
```python
from aiida import orm
from aiida.engine import submit
from aiida_feff.preflight import preflight
from aiida_feff.workflows.ensemble import EnsembleExafsWorkChain

builder = EnsembleExafsWorkChain.get_builder_from_protocol(
    orm.load_code("feff@<computer>"),
    trajectory=trajectory_node,
    absorber="Fe",          # int, element symbol, "Fe:0,1", or list[int]
    edge="K",
    protocol="moderate",    # fast (4.0 Å) | moderate (5.5 Å) | precise (8.0 Å)
    overrides={
        "sample_interval": 5,
        "python_code": orm.load_code("python3@<computer>"),
        "path_cw_threshold": 5.0,  # needed to populate v4 /top_paths for path attribution
        # "batch_size": 64,        # recommended on HPC for large ensembles
    },
)
report = preflight(builder)
assert report.ok, [i.message for i in report.errors]
# Confirm report.plan and report.warnings with the user, then:
ens_wc = submit(builder)
```

Verify completion and inspect the archive:
```bash
verdi data feff summarise <ENS_PK> --json
verdi data feff diagnose <ENS_PK> --json   # if status != "finished"
```
Confirm `archive.format_version == 4`, finite `archive.radius`, and non-empty `archive.get_top_paths()` before path-level attribution. Note that exit `301` is `status="failed"` with `partial=True` (surviving outputs are usable, check `n_failed` and `k_coverage_full`).

### 2. Run Fit A, site grouping, peak attribution, and site-group weights (`feff.compare`)
Inspect the raw experimental file first (format `.prj` / ASCII, column order, Athena group names via `list_experimental_groups(exp_file)`).

```python
from aiida_feff.workflows.comparison import ExafsComparisonWorkChain

cmp_builder = ExafsComparisonWorkChain.get_builder()
cmp_builder.archive = ens_wc.outputs.archive
cmp_builder.experiment_file = orm.SinglefileData(file="<experiment_file>")
cmp_builder.import_params = orm.Dict({"labels": ["k", "chi"], "autobk": False})  # or {"group": "..."}
cmp_builder.fit_params = orm.Dict({"ft_params": {"kmin": 3.0, "kmax": 12.0}, "rrange": [1.0, 3.0]})
cmp_builder.group_params = orm.Dict({"tol": 0.15})
cmp_builder.attribution_params = orm.Dict({"by": "paths"})  # or "sites" / "site_groups"

cmp_wc = submit(cmp_builder)
```

Read the compact summary (never dumps 400-point curve arrays):
```bash
verdi data feff summarise <CMP_PK> --json
```
Check `fit.rfactor`, `fit.chi2_reduced`, `fit.params` (`s02`, `e0_shift`), `site_groups`, `site_group_weights`, `peaks` (signed projections + `unassigned` sum to 1), and every entry in `warnings`.

### 3. Run Fit B: static FEFF paths + MD thermal σ² (`feff.fit_static`)
`StaticFitWorkChain` runs one single-structure `EnsembleExafsWorkChain` (`path_cw_threshold=0.0`, `criteria="1.0 0.5"`) on `static_structure` (or `average_trajectory_structure(trajectory)` when omitted), pools those paths, and fits against experiment using MD thermal σ² from `trajectory`. Passing `ensemble_archive` adds the side-by-side `comparison` (`fit_a`, `b0`, `fit_b`).

```python
from aiida_feff.workflows.fit_static import StaticFitWorkChain

fit_b_builder = StaticFitWorkChain.get_builder()
fit_b_builder.code = orm.load_code("feff@<computer>")
fit_b_builder.python_code = orm.load_code("python3@<computer>")
fit_b_builder.trajectory = trajectory_node
fit_b_builder.parameters = ens_wc.inputs.parameters
fit_b_builder.experiment = cmp_wc.outputs.experiment        # reuse imported XasData
fit_b_builder.ensemble_archive = ens_wc.outputs.archive     # enables Fit A / B0 / Fit B comparison
fit_b_builder.fit_params = orm.Dict({
    "sigma2": "md",           # "md" (fixed) or "free"
    "deltar_mode": "isotropic",
    "rrange": [1.0, 3.0],
})

fit_b_wc = submit(fit_b_builder)
```

Summarise and diagnose via the same CLI:
```bash
verdi data feff summarise <FIT_B_PK> --json
verdi data feff diagnose <FIT_B_PK> --json
```

### 4. Score an external model (optional)
To compare an external Artemis/FEFFIT model under identical FT and noise conventions:
```python
from aiida_feff.calcfunctions.comparison import score_external_spectrum

scored = score_external_spectrum(
    cmp_wc.outputs.experiment,
    external_model_xas,
    orm.Dict({"ft_params": {"kmin": 3.0, "kmax": 12.0}, "rrange": [1.0, 3.0]}),
)
```

### 5. Report results
Cite the AiiDA PKs and UUIDs for `feff.ensemble` (and its `archive` and `chir`), `feff.compare`, and `feff.fit_static`. Report Fit A vs B0 vs Fit B R-factors, `chi2_reduced`, `s02`, `e0_shift`, isotropic `alpha` (or shell ΔR), dominant attributed peaks/paths, site-group weights, and any warnings (`rmax_valid`, `truncation_fraction`, `unassigned`, correlations, or partial-failure counts).
