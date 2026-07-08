#!/usr/bin/env python3
"""Branching process extinction simulation for Andes hantavirus.

Sweeps R0 (2-7) and I0 (1-10) to estimate the probability of stochastic
extinction in an infinite susceptible population. Uses the LogNormal-mixed
Poisson offspring distribution implied by the infectious period prior from
the cruise outbreak SEIR model.

The incubation period does not affect extinction probability in infinite S
(it is a pure time delay), so we use a generation-based Galton-Watson
branching process driven solely by the infectious period distribution.
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import common

ROOT = common.ROOT
TABLE_DIR = common.TABLE_DIR
FIGURE_DIR = common.FIGURE_DIR
DIAG_DIR = common.DIAG_DIR
DIAG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(DIAG_DIR / "matplotlib_cache"))

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from scipy.interpolate import RegularGridInterpolator

matplotlib.rcParams.update({
    "font.family": "Arial",
    "font.sans-serif": ["Arial"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# ── Parameters ──────────────────────────────────────────────────────────────

R0_VALUES = [2.0, 2.5, 2.8, 3.0, 3.5, 4.0, 4.28, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0]
I0_MAX = 10
N_SIMS = 10_000
MAX_CASES = 10_000
EXTINCTION_THRESHOLD = 50   # total cases below this = extinction
SUBSTANTIAL_THRESHOLD = 500  # total cases above this = substantial outbreak

# Infectious period: LogNormal(log(7), 0.35)  (prior from SEIR model)
MU_INF = np.log(7.0)        # median 7 days
SIGMA_INF = 0.35
MEAN_INF = np.exp(MU_INF + SIGMA_INF**2 / 2)  # ~7.44 days

# Incubation period parameters (for reporting only; does not affect results)
INCUBATION_MEAN = 18.0
INCUBATION_SD = 7.0

# Case fatality rate (literature-based, for reporting only)
CFR = 0.37

SEED = 20260514
rng = np.random.default_rng(SEED)

QUARANTINE_ENDPOINT = "local_confirmed_probable"
QUARANTINE_POPULATION = 181
QUARANTINE_SCENARIO = "single_imported_human_transmission"
QUARANTINE_CHANGE_POINT = "2026-05-04"
QUARANTINE_INCUBATION_MEAN = 18.0
QUARANTINE_INCUBATION_SD = 7.0
QUARANTINE_R_POST_VALUES = [1.20, 0.90, 0.60, 0.30]
QUARANTINE_GRID_PATH = TABLE_DIR / "branching_quarantine_heatmap_grid.csv"
QUARANTINE_DESCRIPTION_PATH = TABLE_DIR / "branching_quarantine_heatmap_description.md"

# Equivalent to paletteer_c("grDevices::Earth", 30) and
# paletteer_c("grDevices::Burg", 30), generated with grDevices::hcl.colors.
PALETTE_EARTH_30 = [
    "#A36B2B", "#A87436", "#AC7C40", "#B1854A", "#B68E53",
    "#BB975D", "#C0A068", "#C5A872", "#CAB17C", "#CFBA86",
    "#D4C391", "#D9CB9C", "#DFD4A7", "#E4DDB1", "#EAE6BC",
    "#E6E7C3", "#D9E0C3", "#CED8C2", "#C5D0C0", "#BCC9BB",
    "#AEC3B2", "#9FBDAB", "#90B7A5", "#7FB1A2", "#6FAB9F",
    "#5DA59E", "#4C9E9E", "#3C979E", "#2E8F9F", "#2686A0",
]
PALETTE_BURG_30 = [
    "#FFC5C7", "#FFBEC1", "#FBB8BC", "#F6B1B6", "#F3ABB0",
    "#EFA4AB", "#EB9DA5", "#E796A0", "#E3909B", "#E08996",
    "#DC8290", "#D87B8B", "#D47487", "#D16D82", "#CD667D",
    "#C95E78", "#C65774", "#BF5270", "#B84D6C", "#B04968",
    "#A94564", "#A14160", "#9A3D5C", "#923958", "#8B3554",
    "#843150", "#7C2D4C", "#752A47", "#6E2643", "#67223F",
]


# ── Simulation ──────────────────────────────────────────────────────────────

def simulate_chain(I0: int, R0: float) -> int:
    """Run one branching process and return total number of infections.

    Generation-based Galton-Watson process. Each infectious individual
    generates Poisson(beta * T_inf) offspring where T_inf is their
    LogNormal-distributed infectious period.
    """
    beta = R0 / MEAN_INF
    current_gen = I0
    total = I0

    while current_gen > 0 and total < MAX_CASES:
        T_infs = rng.lognormal(MU_INF, SIGMA_INF, current_gen)
        offspring = rng.poisson(beta * T_infs)
        current_gen = int(offspring.sum())
        if total + current_gen >= MAX_CASES:
            return MAX_CASES
        total += current_gen

    return total


def run_sweep() -> list[dict]:
    """Run Monte Carlo grid: R0 values × I0 range."""
    results = []
    n_combos = len(R0_VALUES) * I0_MAX
    combo_i = 0

    for R0 in R0_VALUES:
        for I0 in range(1, I0_MAX + 1):
            combo_i += 1
            extinctions = 0
            substantial = 0
            final_sizes = []

            for _ in range(N_SIMS):
                fs = simulate_chain(I0, R0)
                final_sizes.append(fs)
                if fs < EXTINCTION_THRESHOLD:
                    extinctions += 1
                if fs >= SUBSTANTIAL_THRESHOLD:
                    substantial += 1

            p_ext = extinctions / N_SIMS
            p_sub = substantial / N_SIMS
            p_ext_analytic = (1.0 / R0) ** I0

            results.append({
                "R0": R0,
                "I0": I0,
                "P_extinction": p_ext,
                "P_substantial": p_sub,
                "P_extinction_analytical": min(p_ext_analytic, 1.0),
                "mean_final_size": np.mean(final_sizes),
                "median_final_size": np.median(final_sizes),
                "n_sims": N_SIMS,
            })
            print(
                f"[{combo_i:3d}/{n_combos}] "
                f"R0={R0:4.2f}  I0={I0:2d}  "
                f"P_ext={p_ext:.4f}  P_sub={p_sub:.4f}  "
                f"P_ext_an={(1/R0)**I0:.4f}"
            )

    return results


def run_single_r0(r0: float) -> list[dict]:
    """Run the canonical simulation for one R0 across I0=1-10."""
    results = []
    for combo_i, i0 in enumerate(range(1, I0_MAX + 1), 1):
        extinctions = 0
        substantial = 0
        final_sizes = []
        for _ in range(N_SIMS):
            final_size = simulate_chain(i0, r0)
            final_sizes.append(final_size)
            if final_size < EXTINCTION_THRESHOLD:
                extinctions += 1
            if final_size >= SUBSTANTIAL_THRESHOLD:
                substantial += 1
        row = {
            "R0": r0,
            "I0": i0,
            "P_extinction": extinctions / N_SIMS,
            "P_substantial": substantial / N_SIMS,
            "P_extinction_analytical": min((1.0 / r0) ** i0, 1.0),
            "mean_final_size": np.mean(final_sizes),
            "median_final_size": np.median(final_sizes),
            "n_sims": N_SIMS,
        }
        results.append(row)
        print(
            f"[{combo_i:2d}/{I0_MAX}] R0={r0:.2f} I0={i0:2d} "
            f"P_ext={row['P_extinction']:.4f} "
            f"P_sub={row['P_substantial']:.4f}"
        )
    return results


def merge_r0_results(existing: list[dict], new_rows: list[dict], r0: float) -> list[dict]:
    """Replace one R0 block and return the full table in grid order."""
    merged = [row for row in existing if not np.isclose(row["R0"], r0)]
    merged.extend(new_rows)
    return sorted(merged, key=lambda row: (row["R0"], row["I0"]))


# ── Output ──────────────────────────────────────────────────────────────────

def save_table(results: list[dict]) -> Path:
    """Write extinction probability table as CSV."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLE_DIR / "branching_extinction_probabilities.csv"

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "R0", "I0", "P_extinction", "P_substantial",
            "P_extinction_analytical", "mean_final_size",
            "median_final_size", "n_sims",
        ])
        writer.writeheader()
        writer.writerows(results)

    print(f"\nTable saved: {path}")
    return path


def plot_extinction_curves(results: list[dict]) -> Path:
    """Plot P(extinction) vs I0, one line per R0 value."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / "branching_extinction_curve.png"

    # Reshape into arrays
    results_array = np.array([
        (r["R0"], r["I0"], r["P_extinction"], r["P_extinction_analytical"])
        for r in results
    ])
    I0_vals = np.arange(1, I0_MAX + 1)

    fig, ax = plt.subplots(figsize=(10, 6))

    # Color palette: use a perceptually uniform colormap
    cmap = plt.cm.viridis
    n_curves = len(R0_VALUES)
    colors = cmap(np.linspace(0.05, 0.95, n_curves))

    for idx, R0 in enumerate(R0_VALUES):
        mask = results_array[:, 0] == R0
        p_ext = results_array[mask, 2]

        is_highlight = abs(R0 - 4.28) < 0.01
        lw = 2.5 if is_highlight else 1.2
        ls = "-" if is_highlight else "-"
        alpha = 1.0 if is_highlight else 0.75
        zorder = 10 if is_highlight else 1

        label = f"R0={R0:.2f}" if is_highlight else f"R0={R0:.1f}"
        if abs(R0 - 4.28) < 0.01:
            label += " (estimated)"

        ax.plot(
            I0_vals, p_ext,
            color=colors[idx], linewidth=lw, linestyle=ls,
            alpha=alpha, zorder=zorder, label=label,
        )

        # Plot analytical benchmark as faint dotted line
        p_ext_an = results_array[mask, 3]
        if is_highlight:
            ax.plot(
                I0_vals, p_ext_an,
                color=colors[idx], linewidth=1.0, linestyle=":",
                alpha=0.5, zorder=0,
                label=f"R0={R0:.2f} analytical (1/R0)^I0",
            )

    ax.set_xlabel("Initial infected individuals (I0)", fontsize=12)
    ax.set_ylabel("Probability of extinction", fontsize=12)
    ax.set_title(
        "Stochastic Extinction Probability vs Initial Cases\n"
        r"Branching process, infinite $S$, LogNormal infectious period",
        fontsize=13,
    )
    ax.set_yscale("log")
    ax.set_xlim(0.5, I0_MAX + 0.5)
    ax.set_ylim(1e-5, 1.05)
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(
        loc="upper right", fontsize=7.5, ncol=2,
        framealpha=0.9, edgecolor="grey",
    )

    # Add annotation for the extinction thresholds
    ax.axhline(0.05, color="red", linestyle="--", alpha=0.4, linewidth=0.8)
    ax.text(I0_MAX + 0.3, 0.05, "5%", va="center", fontsize=8, color="red", alpha=0.7)
    ax.axhline(0.01, color="red", linestyle="--", alpha=0.25, linewidth=0.6)
    ax.text(I0_MAX + 0.3, 0.01, "1%", va="center", fontsize=8, color="red", alpha=0.5)

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved: {path}")
    return path


def _load_quarantine_projection_rows() -> dict[float, dict[str, str]]:
    """Return canonical projection rows used for the quarantine heatmap panel."""
    proj_path = TABLE_DIR / "projection_summary_42d.csv"
    projection_rows: dict[float, dict[str, str]] = {}
    with open(proj_path, newline="") as f:
        for row in csv.DictReader(f):
            if (
                row["endpoint"] == QUARANTINE_ENDPOINT
                and int(row["population"]) == QUARANTINE_POPULATION
                and row["scenario"] == QUARANTINE_SCENARIO
                and row["change_point"] == QUARANTINE_CHANGE_POINT
                and float(row["incubation_mean"]) == QUARANTINE_INCUBATION_MEAN
                and float(row["incubation_sd"]) == QUARANTINE_INCUBATION_SD
                and row["estimate_r_post"] == "False"
                and row["sweep_id"].startswith(
                    "local_confirmed_probable_N181_inc18sd7_cp20260504_postfixed_"
                )
            ):
                r_val = float(row["r_post_fixed"])
                if r_val in QUARANTINE_R_POST_VALUES:
                    projection_rows[r_val] = row

    missing = [
        r_val for r_val in QUARANTINE_R_POST_VALUES
        if r_val not in projection_rows
    ]
    if missing:
        missing_labels = ", ".join(f"{r_val:.2f}" for r_val in missing)
        raise ValueError(
            "Missing canonical projection rows for quarantine heatmap: "
            f"R_post={missing_labels}"
        )
    return projection_rows


def _load_projection_onward_cases() -> dict[float, int]:
    """Return {r_post_fixed: projected_onward_cases_median} for canonical rows."""
    projection_rows = _load_quarantine_projection_rows()
    return {
        r_val: int(round(float(row["projected_onward_cases_median"])))
        for r_val, row in projection_rows.items()
    }


def build_quarantine_grid(i0_values: list[int]) -> list[dict]:
    """Build the tidy grid behind the quarantine heatmap panel."""
    projection_rows = _load_quarantine_projection_rows()
    grid_rows: list[dict] = []

    for r_val in QUARANTINE_R_POST_VALUES:
        source_row = projection_rows[r_val]
        projected_median = float(source_row["projected_onward_cases_median"])
        projected_q025 = float(source_row["projected_onward_cases_q025"])
        projected_q975 = float(source_row["projected_onward_cases_q975"])

        for i0 in i0_values:
            remaining_fraction = min(i0 / projected_median, 1.0)
            cases_to_prevent = max(projected_median - i0, 0.0)
            quarantine_proportion = max(0.0, 1.0 - i0 / projected_median)

            grid_rows.append({
                "endpoint": source_row["endpoint"],
                "population": int(source_row["population"]),
                "scenario": source_row["scenario"],
                "source_date": source_row["source_date"],
                "projection_horizon_end": source_row["projection_horizon_end"],
                "projection_horizon_days": int(source_row["projection_horizon_days"]),
                "change_point": source_row["change_point"],
                "incubation_mean": float(source_row["incubation_mean"]),
                "incubation_sd": float(source_row["incubation_sd"]),
                "serial_interval_mean": float(source_row["serial_interval_mean"]),
                "serial_interval_sd": float(source_row["serial_interval_sd"]),
                "r_post_fixed": r_val,
                "r_post_label": f"R={r_val:.2f}",
                "projected_onward_cases_median": projected_median,
                "projected_onward_cases_q025": projected_q025,
                "projected_onward_cases_q975": projected_q975,
                "target_initial_infected_i0": i0,
                "heatmap_bin_left": i0 - 1,
                "heatmap_bin_right": i0,
                "cases_to_quarantine_or_prevent": cases_to_prevent,
                "quarantine_proportion_needed": quarantine_proportion,
                "quarantine_percent_needed": 100.0 * quarantine_proportion,
                "remaining_fraction_allowed": remaining_fraction,
                "calculation_note": (
                    "max(0, 1 - target_initial_infected_i0 / "
                    "projected_onward_cases_median)"
                ),
                "source_file": source_row["source_file"],
                "sweep_id": source_row["sweep_id"],
            })

    return grid_rows


def save_quarantine_grid(grid_rows: list[dict]) -> Path:
    """Write the quarantine heatmap grid as a CSV."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "endpoint", "population", "scenario", "source_date",
        "projection_horizon_end", "projection_horizon_days", "change_point",
        "incubation_mean", "incubation_sd", "serial_interval_mean",
        "serial_interval_sd", "r_post_fixed", "r_post_label",
        "projected_onward_cases_median", "projected_onward_cases_q025",
        "projected_onward_cases_q975", "target_initial_infected_i0",
        "heatmap_bin_left", "heatmap_bin_right",
        "cases_to_quarantine_or_prevent", "quarantine_proportion_needed",
        "quarantine_percent_needed", "remaining_fraction_allowed",
        "calculation_note", "source_file", "sweep_id",
    ]

    with open(QUARANTINE_GRID_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(grid_rows)

    print(f"Quarantine heatmap grid saved: {QUARANTINE_GRID_PATH}")
    return QUARANTINE_GRID_PATH


def _fmt_cases(value: float) -> str:
    """Format case counts for prose."""
    if abs(value - round(value)) < 1e-9:
        return f"{int(round(value))}"
    return f"{value:.1f}"


def _fmt_percent(value: float) -> str:
    """Format proportions as percentages for prose."""
    return f"{100.0 * value:.1f}%"


def write_quarantine_description(grid_rows: list[dict]) -> Path:
    """Write manuscript-style prose describing the quarantine grid values."""
    rows_by_r = {
        r_val: [row for row in grid_rows if row["r_post_fixed"] == r_val]
        for r_val in QUARANTINE_R_POST_VALUES
    }
    n_by_r = {
        r_val: rows[0]["projected_onward_cases_median"]
        for r_val, rows in rows_by_r.items()
    }

    n_sentence = ", ".join(
        f"{_fmt_cases(n_by_r[r_val])} for R_post={r_val:.2f}"
        for r_val in sorted(n_by_r)
    )
    i0_min_sentence = ", ".join(
        (
            f"{_fmt_cases(rows_by_r[r_val][0]['cases_to_quarantine_or_prevent'])} "
            f"of {_fmt_cases(n_by_r[r_val])} projected onward cases "
            f"({_fmt_percent(rows_by_r[r_val][0]['quarantine_proportion_needed'])}) "
            f"for R_post={r_val:.2f}"
        )
        for r_val in sorted(rows_by_r)
    )
    i0_10_rows = {
        r_val: next(
            row for row in rows
            if row["target_initial_infected_i0"] == max(
                r["target_initial_infected_i0"] for r in rows
            )
        )
        for r_val, rows in rows_by_r.items()
    }
    i0_max_sentence = ", ".join(
        (
            f"{_fmt_cases(i0_10_rows[r_val]['cases_to_quarantine_or_prevent'])} "
            f"of {_fmt_cases(n_by_r[r_val])} "
            f"({_fmt_percent(i0_10_rows[r_val]['quarantine_proportion_needed'])}) "
            f"for R_post={r_val:.2f}"
        )
        for r_val in sorted(i0_10_rows)
    )

    text = (
        "# Branching Quarantine Heatmap Grid Description\n\n"
        "The quarantine panel under the branching-process extinction heatmap "
        "translates the source-date anchored SEIR projection into the fraction "
        "of projected onward infections that would need to be prevented, "
        "isolated, or otherwise removed from transmission so that only a target "
        "number of potentially infectious individuals remains. The calculation "
        "uses the canonical confirmed-plus-probable analysis with population "
        "181, the single-imported human-transmission scenario, an 18-day mean "
        "and 7-day standard deviation incubation and serial-interval assumption, "
        "and a 4 May 2026 post-control change point. The median projected "
        f"onward case counts used by the grid are {n_sentence}.\n\n"
        "For each heatmap bin with target initial infected count I0=k, the "
        "quarantine value is calculated as max(0, 1 - k / N), where N is the "
        "median number of projected onward cases for the corresponding fixed "
        "post-control reproduction number. This means that darker cells do not "
        "represent an independent transmission estimate; they represent the "
        "fraction of the SEIR-projected onward infections that would need to be "
        "blocked to leave no more than k infections available to seed the "
        "branching process.\n\n"
        "At the strictest displayed target, where the remaining seed count is "
        f"I0=1, the model implies that quarantine or equivalent prevention "
        f"would need to remove {i0_min_sentence}. At the least strict displayed "
        f"target, where the remaining seed count is I0=10, the corresponding "
        f"values are {i0_max_sentence}. Intermediate heatmap cells follow the "
        "same linear calculation and are written in the CSV grid, so the figure "
        "can be checked directly against the underlying values rather than "
        "read only from color intensity.\n\n"
        "These values should be interpreted as scenario-specific prevention "
        "targets rather than observed quarantine coverage. They depend on the "
        "median SEIR projection, the assumed fixed R_post value, and the working "
        "hypothesis that the projected cases would be capable of onward "
        "human-to-human transmission if not prevented. The uncertainty interval "
        "for projected onward cases remains in the projection summary table and "
        "should be considered when using the heatmap for manuscript inference.\n"
    )

    with open(QUARANTINE_DESCRIPTION_PATH, "w", newline="") as f:
        f.write(text)

    print(f"Quarantine description saved: {QUARANTINE_DESCRIPTION_PATH}")
    return QUARANTINE_DESCRIPTION_PATH


def plot_heatmap(results: list[dict]) -> Path:
    """Plot heatmap with quarantine-proportion tracks below."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / "branching_extinction_heatmap.png"
    pdf_path = FIGURE_DIR / "branching_extinction_heatmap.pdf"

    # ── Build 2D grid from results ─────────────────────────────────────────
    results_array = np.array([
        (r["R0"], r["I0"], r["P_extinction"]) for r in results
    ])
    R0_uniq = np.array(sorted(set(results_array[:, 0])))
    I0_uniq = np.array(sorted(set(results_array[:, 1])))
    n_R0 = len(R0_uniq)
    n_I0 = len(I0_uniq)

    P_grid = np.zeros((n_R0, n_I0))
    for i, R0 in enumerate(R0_uniq):
        mask = results_array[:, 0] == R0
        rows = results_array[mask]
        rows = rows[rows[:, 1].argsort()]
        P_grid[i, :] = rows[:, 2]

    P_grid = np.clip(P_grid, 1e-6, 1.0)

    # ── Quarantine proportion data ──────────────────────────────────────────
    r_order = [1.20, 0.90, 0.60, 0.30]
    quarantine_grid = build_quarantine_grid([int(v) for v in I0_uniq])
    save_quarantine_grid(quarantine_grid)
    write_quarantine_description(quarantine_grid)

    q_data = np.zeros((len(r_order), n_I0))
    r_index = {r_val: i for i, r_val in enumerate(r_order)}
    i0_index = {int(i0): j for j, i0 in enumerate(I0_uniq)}
    for row in quarantine_grid:
        i = r_index[float(row["r_post_fixed"])]
        j = i0_index[int(row["target_initial_infected_i0"])]
        q_data[i, j] = float(row["quarantine_proportion_needed"])

    # ── Figure layout ──────────────────────────────────────────────────────
    fig = plt.figure(figsize=(9, 8.5), constrained_layout=True)
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[5, 1], hspace=0.06)
    ax_heatmap = fig.add_subplot(gs[0])
    ax_quarantine = fig.add_subplot(gs[1])

    # ── Heatmap (top panel) ────────────────────────────────────────────────
    cmap_bg = matplotlib.colors.LinearSegmentedColormap.from_list(
        "grDevices_Earth", PALETTE_EARTH_30, N=256
    )
    norm = matplotlib.colors.PowerNorm(gamma=0.35, vmin=0.0, vmax=0.30, clip=True)

    im = ax_heatmap.imshow(
        P_grid,
        origin="lower",
        cmap=cmap_bg,
        norm=norm,
        aspect="auto",
        interpolation="nearest",
        extent=[
            0, len(I0_uniq),
            float(R0_uniq[0]) - 0.25, float(R0_uniq[-1]) + 0.25,
        ],
    )

    # Contour overlays
    I0_fine = np.linspace(float(I0_uniq[0]), float(I0_uniq[-1]), 300)
    R0_fine = np.linspace(float(R0_uniq[0]), float(R0_uniq[-1]), 240)
    try:
        interpolator = RegularGridInterpolator(
            (R0_uniq.astype(float), I0_uniq.astype(float)),
            np.log10(P_grid),
            bounds_error=False,
            fill_value=None,
        )
        R0_mesh, I0_mesh = np.meshgrid(R0_fine, I0_fine, indexing="ij")
        points = np.column_stack([R0_mesh.ravel(), I0_mesh.ravel()])
        log10_p_fine = interpolator(points).reshape(R0_mesh.shape)
        I0_plot = I0_fine - 0.5

        contour_levels = [0.01, 0.05, 0.10]
        valid_levels = [
            level for level in contour_levels
            if P_grid.min() < level < P_grid.max()
        ]
        if valid_levels:
            CS = ax_heatmap.contour(
                I0_plot, R0_fine, log10_p_fine,
                levels=np.log10(valid_levels),
                colors="white",
                linewidths=1.0,
                alpha=0.9,
                linestyles="solid",
            )
            contour_labels = {
                np.log10(level): f"{level:.0%}"
                for level in valid_levels
            }
            ax_heatmap.clabel(
                CS, inline=True, fontsize=7, fmt=contour_labels, colors="white",
            )
    except Exception:
        pass

    # Heatmap colorbar
    cbar = fig.colorbar(im, ax=ax_heatmap, shrink=0.82, pad=0.02)
    cbar.set_label("P(extinction)", fontsize=11)
    tick_vals = [0.0, 0.01, 0.05, 0.10, 0.20, 0.30]
    cbar.set_ticks(tick_vals)
    cbar.set_ticklabels(["0%", "1%", "5%", "10%", "20%", "30%"])

    ax_heatmap.set_ylabel("Reproduction number (R0)", fontsize=12)
    ax_heatmap.set_title(
        "Stochastic Extinction Probability\n"
        r"Branching process, infinite $S$, LogNormal infectious period",
        fontsize=13,
    )
    ax_heatmap.set_xlim(0, len(I0_uniq))
    ax_heatmap.set_ylim(float(R0_uniq[0]) - 0.25, float(R0_uniq[-1]) + 0.25)
    ax_heatmap.set_xticks(np.arange(0, len(I0_uniq) + 1))
    ax_heatmap.set_xticklabels([])
    ax_heatmap.set_yticks([2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0])

    # ── Quarantine tracks (bottom panel) ───────────────────────────────────
    q_cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "grDevices_Burg", PALETTE_BURG_30, N=256
    )
    q_norm = matplotlib.colors.Normalize(vmin=0.0, vmax=1.0)

    x_edges = np.arange(n_I0 + 1)
    y_edges = np.arange(len(r_order) + 1)
    q_plot = q_data[::-1, :]
    im_q = ax_quarantine.pcolormesh(
        x_edges,
        y_edges,
        q_plot,
        cmap=q_cmap,
        norm=q_norm,
        shading="flat",
    )

    ax_quarantine.set_ylim(0, len(r_order))
    ax_quarantine.set_yticks(np.arange(len(r_order)) + 0.5)
    ax_quarantine.set_yticklabels(
        [f"R={r:.2f}" for r in reversed(r_order)], fontsize=9
    )
    ax_quarantine.set_ylabel("SEIR projection", fontsize=10)
    ax_quarantine.set_xlim(0, len(I0_uniq))
    ax_quarantine.set_xticks(np.arange(0, len(I0_uniq) + 1))
    ax_quarantine.set_xlabel(
        "Initial infected individuals bin (0-1 = I0=1)", fontsize=12
    )

    cbar_q = fig.colorbar(
        im_q, ax=ax_quarantine, shrink=0.82, pad=0.02
    )
    cbar_q.set_label("Quarantine proportion needed", fontsize=9, labelpad=8)
    cbar_q.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbar_q.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])

    fig.savefig(path, dpi=200, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Heatmap saved: {path}")
    print(f"Heatmap PDF saved: {pdf_path}")
    return path


def print_summary(results: list[dict]):
    """Print key findings."""
    print("\n" + "=" * 72)
    print("Key findings: minimum I0 needed for P(extinction) < 5%")
    print("-" * 72)
    print(f"{'R0':>8}  {'I0_min (5%)':>12}  {'I0_min (1%)':>12}  {'P_ext at I0=1':>14}")
    print("-" * 72)

    for R0 in R0_VALUES:
        rows = [r for r in results if abs(r["R0"] - R0) < 0.005]
        i0_5pct = next((r["I0"] for r in rows if r["P_extinction"] < 0.05), None)
        i0_1pct = next((r["I0"] for r in rows if r["P_extinction"] < 0.01), None)
        p_ext_1 = rows[0]["P_extinction"]
        p_ext_1_an = rows[0]["P_extinction_analytical"]

        i0_5_str = str(i0_5pct) if i0_5pct else ">20"
        i0_1_str = str(i0_1pct) if i0_1pct else ">20"
        marker = " <<<" if abs(R0 - 4.28) < 0.01 else ""
        print(
            f"{R0:8.2f}  {i0_5_str:>12}  {i0_1_str:>12}  "
            f"{p_ext_1:.4f} (an: {p_ext_1_an:.4f}){marker}"
        )

    print("=" * 72)
    print(f"Infectious period: LogNormal(median={np.exp(MU_INF):.0f}d, sigma={SIGMA_INF})")
    print(f"Mean infectious period: {MEAN_INF:.2f} days")
    print(f"Incubation period: LogNormal(mean={INCUBATION_MEAN}d, SD={INCUBATION_SD}d) [timing only]")
    print(f"CFR: {CFR:.0%} [affects fatality count, not transmission]")
    print(f"Simulations per (R0, I0) combination: {N_SIMS:,}")
    print(f"Total simulations: {len(R0_VALUES) * I0_MAX * N_SIMS:,}")


# ── Cached data loader ───────────────────────────────────────────────────────

def load_cached_results() -> list[dict]:
    """Load extinction probabilities from cached CSV."""
    cached_path = TABLE_DIR / "branching_extinction_probabilities.csv"
    results: list[dict] = []
    with open(cached_path, newline="") as f:
        for row in csv.DictReader(f):
            results.append({
                "R0": float(row["R0"]),
                "I0": int(row["I0"]),
                "P_extinction": float(row["P_extinction"]),
                "P_substantial": float(row["P_substantial"]),
                "P_extinction_analytical": float(row["P_extinction_analytical"]),
                "mean_final_size": float(row["mean_final_size"]),
                "median_final_size": float(row["median_final_size"]),
                "n_sims": int(row["n_sims"]),
            })
    return results


# ── Main ────────────────────────────────────────────────────────────────────

def main() -> None:
    plot_only = "--plot-only" in sys.argv
    add_r2p8 = "--add-r2p8" in sys.argv

    if add_r2p8:
        print("Adding R0=2.8 to cached extinction results")
        existing = load_cached_results()
        new_rows = run_single_r0(2.8)
        results = merge_r0_results(existing, new_rows, 2.8)
        save_table(results)
        plot_extinction_curves(results)
        print_summary(results)
    elif plot_only:
        print("Regenerating figures from cached data (--plot-only)")
        results = load_cached_results()
        print(f"Loaded {len(results)} cached extinction probabilities")
    else:
        print("Branching Process Extinction Simulation")
        print(f"R0 sweep: {R0_VALUES[0]:.1f} – {R0_VALUES[-1]:.1f}")
        print(f"I0 range: 1 – {I0_MAX}")
        print(f"Simulations per combination: {N_SIMS:,}")
        print(f"Total combinations: {len(R0_VALUES) * I0_MAX}")
        print()

        results = run_sweep()
        save_table(results)
        plot_extinction_curves(results)
        print_summary(results)

    plot_heatmap(results)


if __name__ == "__main__":
    main()
