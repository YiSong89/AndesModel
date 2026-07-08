# Andes Hantavirus Cruise Ship Outbreak (2026)

**Title:** Model-Based Assessment and Projection of Andes Hantavirus Transmission in the 2026 Cruise Ship Outbreak

## Requirements

- **Software dependencies and versions:** pinned in [`environment.yml`](environment.yml).

## Installation guide

1. Install [Miniforge/conda](https://github.com/conda-forge/miniforge) (or any conda distribution).
2. From the folder directory:
  ```bash
   conda env create -f environment.yml   # or: mamba env create -f environment.yml 
   conda activate andv-cruise-2026
  ```

**Typical install time:** ~10–20 minutes on a standard broadband connection using `mamba`.

## Instructions for use

`Data/` already contains the two case-line and daily-incidence tables used
throughout the manuscript, so the scripts below run directly against them —
no separate data-preparation step is needed. Run everything from the
repository root so the scripts can resolve `Data/` and write to `results/`.

```bash
# 03: two-class superspreader SEIR fit, with p_superspreader fixed to 0
# (collapses the model to a single ordinary infectious class; drop
# --fixed-p-superspreader to estimate the superspreader mixture instead)
python Script/03_run_superspreader_seir.py \
  --fixed-p-superspreader 0.0 \
  --warmup 500 --samples 1000 --chains 2

# 04: discrete branching model with latent transmission links over the
# individual C01-C13 case line
python Script/04_run_discrete_branching_superspreader.py \
  --warmup 1500 --samples 1500 --chains 4
```

Outputs are written under `results/tables/`, `results/figures/`, and
`results/model_diagnostics/` (created on first run).

### Branching-process extinction sweep

`Script/02_branching_process_extinction.py` runs its own R0 x I0 Monte Carlo sweep. Its quarantine-heatmap panel additionally needs four `01_run_numpyro_seir.py` projections — one per fixed
post-control R in `{1.20, 0.90, 0.60, 0.30}` — combined into a single
`results/tables/projection_summary_42d.csv` file with a `source_file` column
recording which run each row came from:

```bash
# Produce the four fixed-R_post projections script 02's quarantine panel needs
for r in 1.20 0.90 0.60 0.30; do
  python Script/01_run_numpyro_seir.py \
    --endpoint local_confirmed_probable --population 181 \
    --change-point 2026-05-04 --incubation-mean 18 --incubation-sd 7 \
    --horizon-days 42 --r-post-fixed "$r" \
    --only-scenario single_imported_human_transmission \
    --warmup 500 --samples 1000 --chains 2 \
    --output-tag "local_confirmed_probable_N181_inc18sd7_cp20260504_postfixed_${r}"
done

# Combine them into the single file script 02 reads, stamping provenance
python - <<'PY'
import pandas as pd
from pathlib import Path

table_dir = Path("results/tables")
r_posts = ["1.20", "0.90", "0.60", "0.30"]
frames = []
for r in r_posts:
    fname = f"projection_summary_42d_local_confirmed_probable_N181_inc18sd7_cp20260504_postfixed_{r}.csv"
    df = pd.read_csv(table_dir / fname)
    df["source_file"] = fname
    frames.append(df)
pd.concat(frames, ignore_index=True).to_csv(table_dir / "projection_summary_42d.csv", index=False)
PY

# Now run the extinction sweep and quarantine heatmap
python Script/02_branching_process_extinction.py
python Script/02_branching_process_extinction.py --plot-only # Iterate on the quarantine grid without repeating the sweep.
```

The full sweep (13 R0 values x 10 I0 values x 10,000 simulations each) takes roughly 10 minutes on a laptop CPU. Result file is`results/tables/branching_extinction_probabilities.csv.`

