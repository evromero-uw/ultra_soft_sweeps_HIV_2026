# HIV within-host linkage: analysis code

Code to reproduce the manuscript figures (`src/paper_draft_04-13/`) and the revision
figures (`src/revision_figures_11-05/`). Data and generated results are **not** included
(see [`data/README.md`](data/README.md)).

## Layout

```
bin/                      Shared modules (data classes, linkage/diversity stats, SLiM-output parsing,
                          and bin/rule_scripts_simulation/ = Snakemake rule scripts for the simulations)
metadata/                 dataset_metadata.py for the 10-1074 and 3BNC117 datasets (resistance sites, palettes)
src/paper_draft_04-13/    Main-text figures (figure_1 ... figure_6), supplementary figures (supp_figs/),
                          and the Snakemake pipelines that generate simulations / iHH
src/revision_figures_11-05/  Revision analyses and figures (one folder per analysis, date-prefixed)
src/upstream/             Upstream producers of inputs used by the figure scripts (see below)
data/                     Inputs go here (not tracked; see data/README.md)
results/                  Created on run; mirrors the src/ folder names (not tracked)
```

Every analysis folder is run **from inside that folder** (scripts use paths relative to it, e.g.
`../../../bin/`, `../../../results/...`). Snakefiles resolve the repository root from their own
location; set `HIV_LINKAGE_ROOT=/path/to/repo` to override.

## Environments

```
conda env create -f environment.yml             # analysis/plotting env, named `biopyth` (Snakefiles use `conda: 'biopyth'`)
conda env create -f environment_snakemake.yml   # workflow runner, named `snakemake`
```
Simulation pipelines also need [SLiM](https://messerlab.org/slim/) 5.x. The simulation Snakefiles call
`shell.prefix("module load SLiM/5.1;")` (a cluster `module` command); remove or adapt that line if SLiM is
already on your `PATH`.

Run a pipeline with, e.g.:
```
conda activate snakemake
cd src/paper_draft_04-13/04-23-2026_sims
snakemake --use-conda --cores 8              # or add a cluster executor profile
```
The original runs used an SGE cluster (`run_analysis.sh` / `cluster.yaml` wrappers); those
site-specific files were intentionally left out.

## Order of operations

1. **Simulations** (SLiM -> parsed genotype/loci tables -> iHH / D' / pi), Snakemake pipelines:
   - `src/paper_draft_04-13/04-23-2026_sims` (main simulations; Figs 2, 4, 5)
   - `src/paper_draft_04-13/04-30-2026_param_sweep`, `05-29-2026_multi_locus`, `06-25-2026_origin_counts`,
     `07-11-2026_matched_origin_counts`, `supp_figs/sim_matching`
   - Revision: `11-06-2026-sims-sel-coeff`, `11-10-2026_sims_200_seqs`, `11-16-2026_sims_200_seqs_no_escape`,
     `11-21-2026_sim_ihh_downsample`, `11-11-2026_sim_ihh_depth_matched`, `12-05-2026_iihh_dists_100_seqs`,
     `11-29-2026_ihh_integration_test`
2. **In vivo iHH/EHH**: `src/paper_draft_04-13/02-19-2026_EHH_10-1074` (10-1074) and
   `src/upstream/ehh_3BNC117` (3BNC117); revision null models: `11-07-2026_ehh_null`,
   `11-08-2026_ehh_null_matched`, `11-11-2026_ehh_null_d0_only`.
3. **Upstream intermediates** consumed by figures:
   - `src/upstream/closest_post_nadir/escape_muts.py` -> `closest_post_nadir_timepoints.csv`
     (post-nadir time-point matching)
   - `src/upstream/param_sweep_standardize/04-23-2026.py` -> `standardized_ihh_binned.csv`
     (parameter-sweep iHH, Fig 6 and supp)
   - `src/revision_figures_11-05/11-10-2026_seq_depth` -> `seq_depth_by_participant.csv`
4. **Plotting scripts** (run directly with `python`, from their own folder).

## Figure -> code map

| Figure | Folder |
|---|---|
| Fig 1 (viral load, escape mutations) | `src/paper_draft_04-13/figure_1` |
| Fig 2 (diversity) | `figure_2` |
| Fig 3 (in vivo iHH) | `figure_3` |
| Fig 4 (simulated diversity / iHH) | `figure_4` |
| Fig 5 (summary iHH, likelihood) | `figure_5` |
| Fig 6 (parameter sweep) | `figure_6` |
| Supplementary figures | `src/paper_draft_04-13/supp_figs/*` |
| Revision: iHH null models | `11-07-2026_plot_ehh_null`, `11-08-2026_plot_ehh_null_matched`, `11-11-2026_ehh_null_d0_only` |
| Revision: sequencing depth, depth-matched sims | `11-10-2026_seq_depth`, `11-14-2026_plot_sim_ihh_depth_matched` |
| Revision: KDE likelihood | `11-17-2026_sim_kde_likelihood` |
| Revision: in vivo iHH curves | `11-17-2026_invivo_ihh_curves` |
| Revision: downsampling-depth sweep | `11-21-2026_sim_ihh_downsample`, `11-22-2026_plot_sim_ihh_downsample`, `12-18-2026_plot_sim_ihh_downsample_reps` |
| Revision: iHH integration / distributions | `11-29-2026_ihh_integration_test`, `12-05-2026_iihh_dists_100_seqs` |
| Revision: combined iHH + KDE figure | `12-06-2026_combined_iihh_kde_figure` |
| Revision: >=5-Pre-SNP standardization variants | `12-09-2026_*_min5*` |
| Revision: selection-coefficient sensitivity | `11-07-2026_sel_coef_sensitivity` |

## Notes
- Each plotting script writes its figure to `results/<tree>/<folder>/`.
- Some scripts are exploratory leftovers kept because figures depend on neighbouring files
  (e.g. `figure_5/_true_before_test.py`, `supp_figs/trial_info.py`).
