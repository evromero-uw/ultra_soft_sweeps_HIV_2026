# Data

No data or results are included in this repository. To reproduce the figures, place the
inputs below under `data/` (paths are relative to the repository root, or to
`$HIV_LINKAGE_ROOT` if set). Generated outputs are written to `results/`, mirroring the
`src/` folder names.

| Path | What it is | Used by |
|---|---|---|
| `data/clyde_westfall_2024_final/10-1074/<participant>/` | In vivo HIV *env* alignments (10-1074 trial) per participant (`885_<participant>_NT_filtered.fasta`, `Linkage_Info/`, ...) | Figures 1-5, EHH/iHH pipelines, revision in vivo panels |
| `data/clyde_westfall_2024_final/3BNC117/<participant>/` | Same, 3BNC117 trial (`835_<participant>_NT.fasta`) | Figure 5 (3BNC117 comparison) |
| `data/clyde_westfall_2024_final/vl_filtered_rebound.csv`, `vl_metadata.csv` | Viral-load / timepoint metadata | Figure 1, time-point matching |
| `data/hxb2_nuc_env.txt` (and `.fasta`) | HXB2 *env* nucleotide reference (public) | SLiM templates, coordinate mapping |
| `data/EHH_values/`, `data/elife-11282-fig5-data1-v2/` | Published reference tables (diversity values; eLife 2017 Fig. 5 data) | Diversity comparisons |
| `data/slim_simulations/<run>/` | SLiM forward-simulation output | **Generated** by the simulation Snakefiles (see README) |

The in vivo sequences are not redistributed here; see the paper's data-availability statement.
Simulation data can be regenerated from the simulation Snakefiles listed in the top-level README.

`dataset_metadata.py` (resistance-site coordinates and palettes), which the original project kept
alongside the sequences, is in `metadata/`.
