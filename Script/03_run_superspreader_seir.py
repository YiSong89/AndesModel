#!/usr/bin/env python3
"""Fit a two-infectious-class SEIR model to DON604 data through 27 May 2026.

Each newly infectious person enters either an ordinary infectious compartment
or a superspreader infectious compartment. The superspreader probability is
``p_superspreader``. The two classes have separate reproduction numbers but
share the same infectious-period distribution and post-control reduction.

With aggregate incidence and equal infectious periods, the likelihood mainly
identifies the weighted reproduction number
``(1-p) * R_ordinary + p * R_superspreader``. Component estimates are therefore
reported as a sensitivity decomposition with an explicit identifiability note.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

import common

ROOT = common.ROOT
TABLE_ROOT = common.TABLE_DIR
DEFAULT_OUTPUT_DIR = TABLE_ROOT / "superspreader_through20260527"
FIGURE_DIR = common.FIGURE_DIR
DIAG_DIR = common.DIAG_DIR

SCENARIO = "single_imported_superspreader_mixture"
IDENTIFIABILITY_NOTE = (
    "Aggregate incidence with equal infectious periods primarily identifies "
    "R_effective=(1-p)*R_ordinary+p*R_superspreader; component values are "
    "partly prior-driven without individual transmission links."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="local_confirmed_probable")
    parser.add_argument("--population", type=int, default=181)
    parser.add_argument("--fit-end-date", default="2026-05-27")
    parser.add_argument(
        "--incidence-path",
        type=Path,
        default=common.DAILY_INCIDENCE_PATH,
        help="Daily onset-incidence CSV. Relative paths are resolved from the repository root.",
    )
    parser.add_argument(
        "--projection-days",
        type=int,
        default=42,
        help="Number of dates projected after the fit-end date.",
    )
    parser.add_argument("--change-point", default="2026-05-04")
    parser.add_argument("--incubation-mean", type=float, default=18.0)
    parser.add_argument("--incubation-sd", type=float, default=7.0)
    parser.add_argument(
        "--incubation-prior-median",
        type=float,
        default=None,
        help=(
            "Optional direct median for the incubation-period LogNormal prior. "
            "If omitted, --incubation-mean/--incubation-sd are converted to the "
            "current mean/sd-matched LogNormal prior."
        ),
    )
    parser.add_argument(
        "--incubation-prior-sigma",
        type=float,
        default=None,
        help=(
            "Optional direct log-scale sigma for the incubation-period "
            "LogNormal prior. Must be supplied with --incubation-prior-median."
        ),
    )
    parser.add_argument("--ordinary-r-prior-median", type=float, default=1.5)
    parser.add_argument("--ordinary-r-prior-sigma", type=float, default=0.75)
    parser.add_argument(
        "--superspreader-excess-prior-median",
        type=float,
        default=4.0,
        help="Prior median for R_super/R_ordinary - 1.",
    )
    parser.add_argument("--superspreader-excess-prior-sigma", type=float, default=0.75)
    parser.add_argument("--p-prior-alpha", type=float, default=1.0)
    parser.add_argument("--p-prior-beta", type=float, default=9.0)
    parser.add_argument(
        "--fixed-p-superspreader",
        type=float,
        default=None,
        help=(
            "Fix the probability that a newly infectious case enters the "
            "superspreader class. Setting this to 0 reduces the model to a "
            "single ordinary infectious class."
        ),
    )
    parser.add_argument("--control-prior-alpha", type=float, default=2.0)
    parser.add_argument("--control-prior-beta", type=float, default=5.0)
    parser.add_argument("--infectious-prior-median", type=float, default=7.0)
    parser.add_argument("--infectious-prior-sigma", type=float, default=0.35)
    parser.add_argument("--reporting-prior-alpha", type=float, default=20.0)
    parser.add_argument("--reporting-prior-beta", type=float, default=1.5)
    parser.add_argument("--overdispersion-prior-rate", type=float, default=2.0)
    parser.add_argument(
        "--fixed-postcontrol-r",
        type=float,
        default=None,
        help=(
            "Fix both ordinary and superspreader reproduction numbers after the "
            "change point. Use 0 for complete cessation of new transmission."
        ),
    )
    parser.add_argument("--warmup", type=int, default=int(os.environ.get("HANTA_NUMPYRO_WARMUP", "1200")))
    parser.add_argument("--samples", type=int, default=int(os.environ.get("HANTA_NUMPYRO_SAMPLES", "1200")))
    parser.add_argument("--chains", type=int, default=int(os.environ.get("HANTA_NUMPYRO_CHAINS", "4")))
    parser.add_argument("--target-accept-prob", type=float, default=0.97)
    parser.add_argument("--seed", type=int, default=20260527)
    parser.add_argument("--output-tag", default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Relative paths are resolved under results/tables.",
    )
    return parser.parse_args()


def default_output_tag(args: argparse.Namespace) -> str:
    cp = pd.Timestamp(args.change_point).strftime("%Y%m%d")
    end = pd.Timestamp(args.fit_end_date).strftime("%Y%m%d")
    post_tag = (
        "_postestimated"
        if args.fixed_postcontrol_r is None
        else f"_postfixed{args.fixed_postcontrol_r:.2f}".replace(".", "p")
    )
    p_tag = (
        ""
        if args.fixed_p_superspreader is None
        else f"_pfixed{args.fixed_p_superspreader:.2f}".replace(".", "p")
    )
    return (
        f"{args.endpoint}_N{args.population}_inc{args.incubation_mean:g}"
        f"sd{args.incubation_sd:g}_cp{cp}_superspreader"
        f"{p_tag}{post_tag}_through{end}"
    ).replace(".", "p")


def output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        return (
            args.output_dir
            if args.output_dir.is_absolute()
            else TABLE_ROOT / args.output_dir
        )
    if args.fixed_p_superspreader is None:
        return DEFAULT_OUTPUT_DIR
    p_tag = f"{args.fixed_p_superspreader:.2f}".replace(".", "p")
    end = pd.Timestamp(args.fit_end_date).strftime("%Y%m%d")
    return TABLE_ROOT / f"superspreader_pfixed{p_tag}_through{end}"


def validate_args(args: argparse.Namespace) -> None:
    if (
        args.fixed_p_superspreader is not None
        and not 0.0 <= args.fixed_p_superspreader <= 1.0
    ):
        raise ValueError("--fixed-p-superspreader must be between 0 and 1.")
    if (args.incubation_prior_median is None) != (
        args.incubation_prior_sigma is None
    ):
        raise ValueError(
            "--incubation-prior-median and --incubation-prior-sigma must be "
            "supplied together."
        )
    positive_options = {
        "--ordinary-r-prior-median": args.ordinary_r_prior_median,
        "--ordinary-r-prior-sigma": args.ordinary_r_prior_sigma,
        "--superspreader-excess-prior-median": args.superspreader_excess_prior_median,
        "--superspreader-excess-prior-sigma": args.superspreader_excess_prior_sigma,
        "--control-prior-alpha": args.control_prior_alpha,
        "--control-prior-beta": args.control_prior_beta,
        "--infectious-prior-median": args.infectious_prior_median,
        "--infectious-prior-sigma": args.infectious_prior_sigma,
        "--reporting-prior-alpha": args.reporting_prior_alpha,
        "--reporting-prior-beta": args.reporting_prior_beta,
        "--overdispersion-prior-rate": args.overdispersion_prior_rate,
    }
    if args.incubation_prior_median is not None:
        positive_options["--incubation-prior-median"] = args.incubation_prior_median
        positive_options["--incubation-prior-sigma"] = args.incubation_prior_sigma
    for option, value in positive_options.items():
        if value <= 0:
            raise ValueError(f"{option} must be positive.")


def display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def calculate_waic(log_likelihood: np.ndarray) -> tuple[dict[str, float], pd.DataFrame]:
    """Calculate WAIC from posterior log-likelihood draws by observation."""
    values = np.asarray(log_likelihood, dtype=float)
    if values.ndim != 2:
        raise ValueError(
            "WAIC requires a draw-by-observation log-likelihood matrix; "
            f"received shape {values.shape}."
        )
    n_draws, n_observations = values.shape
    maxima = np.max(values, axis=0)
    lppd_i = maxima + np.log(np.mean(np.exp(values - maxima), axis=0))
    p_waic_i = np.var(values, axis=0, ddof=1)
    elpd_waic_i = lppd_i - p_waic_i
    waic_i = -2.0 * elpd_waic_i
    pointwise = pd.DataFrame(
        {
            "observation_index": np.arange(n_observations),
            "lppd_i": lppd_i,
            "p_waic_i": p_waic_i,
            "elpd_waic_i": elpd_waic_i,
            "waic_i": waic_i,
        }
    )
    summary = {
        "n_posterior_draws": int(n_draws),
        "n_observations": int(n_observations),
        "lppd": float(np.sum(lppd_i)),
        "p_waic": float(np.sum(p_waic_i)),
        "elpd_waic": float(np.sum(elpd_waic_i)),
        "waic": float(np.sum(waic_i)),
        "se_waic": float(
            np.sqrt(n_observations * np.var(waic_i, ddof=1))
        ),
    }
    return summary, pointwise


def load_incidence(args: argparse.Namespace) -> pd.DataFrame:
    incidence_path = (
        args.incidence_path
        if args.incidence_path.is_absolute()
        else ROOT / args.incidence_path
    )
    incidence = common.load_daily_incidence(incidence_path)
    fit = incidence[
        incidence["date"].between(pd.Timestamp("2026-04-01"), pd.Timestamp(args.fit_end_date))
    ].copy()
    if fit.empty:
        raise ValueError("No incidence rows fall in the requested fitting window.")
    return fit.sort_values("date").reset_index(drop=True)


def save_fit_figure(
    predictive: pd.DataFrame,
    summary: pd.DataFrame,
    output_tag: str,
) -> list[Path]:
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    frame = predictive.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["observed_cumulative"] = frame["observed"].cumsum()
    frame["expected_cumulative"] = frame["posterior_expected_mean"].cumsum()
    frame["predictive_cumulative_q025"] = frame["predictive_cumulative_q025"]
    frame["predictive_cumulative_q975"] = frame["predictive_cumulative_q975"]

    values = summary.set_index("parameter")
    fig, ax = plt.subplots(figsize=(9.5, 5.8), constrained_layout=True)
    ax.fill_between(
        frame["date"],
        frame["predictive_cumulative_q025"],
        frame["predictive_cumulative_q975"],
        color="#B8C5D6",
        alpha=0.45,
        linewidth=0,
        label="95% posterior predictive interval",
    )
    ax.plot(
        frame["date"],
        frame["expected_cumulative"],
        color="#0072B2",
        linewidth=2.2,
        label="Posterior mean cumulative fit",
    )
    ax.step(
        frame["date"],
        frame["observed_cumulative"],
        where="post",
        color="#1F2937",
        linewidth=2.3,
        label="Observed cumulative local cases",
    )
    change_point = pd.to_datetime(frame["change_point"].iloc[0])
    ax.axvline(change_point, color="#D55E00", linewidth=1.4)
    ax.text(
        0.985,
        0.96,
        (
            f"p(super) = {values.loc['p_superspreader', 'median']:.2f} "
            f"({values.loc['p_superspreader', 'q025']:.2f}-"
            f"{values.loc['p_superspreader', 'q975']:.2f})\n"
            f"R ordinary, pre = {values.loc['R_ordinary_pre', 'median']:.2f}\n"
            f"R super, pre = {values.loc['R_superspreader_pre', 'median']:.2f}\n"
            f"Effective R, pre = {values.loc['R_effective_pre', 'median']:.2f}\n"
            f"Effective R, post = {values.loc['R_effective_post', 'median']:.2f}"
        ),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "#D1D5DB", "alpha": 0.94},
    )
    ax.set_title("Two-class superspreader SEIR fit through May 27, 2026", loc="left", fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative local cases")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.grid(axis="y", color="#D9DDE3", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")

    png_path = FIGURE_DIR / f"superspreader_seir_fit_{output_tag}.png"
    pdf_path = FIGURE_DIR / f"superspreader_seir_fit_{output_tag}.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    return [png_path, pdf_path]


def run_fit(args: argparse.Namespace) -> dict[str, object]:
    import numpyro

    numpyro.set_host_device_count(args.chains)
    import jax
    import jax.numpy as jnp
    import numpyro.diagnostics as diagnostics
    import numpyro.distributions as dist
    from numpyro.infer import MCMC, NUTS, Predictive, init_to_median
    from numpyro.infer.util import log_likelihood

    csv_output_dir = output_dir(args)
    csv_output_dir.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)

    fit = load_incidence(args)
    output_tag = args.output_tag or default_output_tag(args)
    probability_assumption = (
        "estimated_beta_prior"
        if args.fixed_p_superspreader is None
        else f"fixed_{args.fixed_p_superspreader:.2f}"
    )
    identifiability_note = (
        "p_superspreader was fixed at zero, so the superspreader compartment "
        "is inactive and R_superspreader_pre is reported as zero."
        if args.fixed_p_superspreader is not None
        and math.isclose(args.fixed_p_superspreader, 0.0, abs_tol=1e-12)
        else IDENTIFIABILITY_NOTE
    )
    population = float(args.population)
    change_point = pd.Timestamp(args.change_point)
    change_idx = int((change_point - fit["date"].min()).days)
    dates = fit["date"].dt.strftime("%Y-%m-%d").tolist()
    y_obs_np = fit[args.endpoint].to_numpy(dtype=np.float32)
    imported_np = fit["imported_confirmed_or_probable"].to_numpy(dtype=np.float32)
    y_obs = jnp.asarray(y_obs_np)
    imported = jnp.asarray(imported_np)
    t = jnp.arange(len(fit), dtype=jnp.int32)
    if args.incubation_prior_median is None:
        incubation_mu, incubation_sigma = common.lognormal_mu_sigma(
            args.incubation_mean, args.incubation_sd
        )
        incubation_prior_description = (
            "LogNormal matched to mean "
            f"{args.incubation_mean:g} and sd {args.incubation_sd:g}"
        )
    else:
        incubation_mu = math.log(args.incubation_prior_median)
        incubation_sigma = args.incubation_prior_sigma
        incubation_prior_description = (
            f"LogNormal(log({args.incubation_prior_median:g}), "
            f"{args.incubation_prior_sigma:g})"
        )

    def expected_onsets(
        t_index,
        imported_series,
        r_ordinary_pre,
        r_superspreader_pre,
        p_superspreader,
        control_multiplier,
        incubation_period,
        infectious_period,
        reporting_rate,
    ):
        sigma = 1.0 / incubation_period
        gamma = 1.0 / infectious_period

        def step(carry, idx):
            s, e, i_ordinary, i_super, removed = carry
            post = idx >= change_idx
            control = jnp.where(post, control_multiplier, 1.0)
            r_ordinary = r_ordinary_pre * control
            r_super = r_superspreader_pre * control
            infectious_pressure = (
                r_ordinary * i_ordinary + r_super * i_super
            ) / infectious_period
            new_exposed = jnp.minimum(s, infectious_pressure * s / population)
            new_onsets = sigma * e
            new_ordinary = (1.0 - p_superspreader) * new_onsets
            new_super = p_superspreader * new_onsets
            imported_ordinary = (1.0 - p_superspreader) * imported_series[idx]
            imported_super = p_superspreader * imported_series[idx]
            removed_ordinary = gamma * i_ordinary
            removed_super = gamma * i_super
            next_state = (
                jnp.maximum(s - new_exposed, 0.0),
                jnp.maximum(e + new_exposed - new_onsets, 0.0),
                jnp.maximum(
                    i_ordinary + new_ordinary + imported_ordinary - removed_ordinary,
                    0.0,
                ),
                jnp.maximum(i_super + new_super + imported_super - removed_super, 0.0),
                jnp.maximum(removed + removed_ordinary + removed_super, 0.0),
            )
            return next_state, (
                reporting_rate * new_onsets,
                next_state[2],
                next_state[3],
            )

        initial = (
            jnp.asarray(population),
            jnp.asarray(0.0),
            jnp.asarray(0.0),
            jnp.asarray(0.0),
            jnp.asarray(0.0),
        )
        _, outputs = jax.lax.scan(step, initial, t_index)
        mean_onsets, ordinary_path, super_path = outputs
        return jnp.clip(mean_onsets, 1e-6, None), ordinary_path, super_path

    def model(t_index, imported_series, y=None):
        r_ordinary_pre = numpyro.sample(
            "R_ordinary_pre",
            dist.LogNormal(
                jnp.log(args.ordinary_r_prior_median),
                args.ordinary_r_prior_sigma,
            ),
        )
        if (
            args.fixed_p_superspreader is not None
            and math.isclose(args.fixed_p_superspreader, 0.0, abs_tol=1e-12)
        ):
            # With p=0 the superspreader compartment is structurally empty.
            # Its class-specific R is therefore inactive rather than estimable.
            super_excess = jnp.asarray(0.0)
            r_superspreader_pre = jnp.asarray(0.0)
        else:
            super_excess = numpyro.sample(
                "superspreader_excess_multiplier",
                dist.LogNormal(
                    jnp.log(args.superspreader_excess_prior_median),
                    args.superspreader_excess_prior_sigma,
                ),
            )
            r_superspreader_pre = r_ordinary_pre * (1.0 + super_excess)
        if args.fixed_p_superspreader is None:
            p_superspreader = numpyro.sample(
                "p_superspreader", dist.Beta(args.p_prior_alpha, args.p_prior_beta)
            )
        else:
            p_superspreader = jnp.asarray(float(args.fixed_p_superspreader))
            numpyro.deterministic("p_superspreader", p_superspreader)
        if args.fixed_postcontrol_r is None:
            control_multiplier = numpyro.sample(
                "control_multiplier",
                dist.Beta(args.control_prior_alpha, args.control_prior_beta),
            )
        else:
            # A fixed absolute post-control R of zero implies a zero multiplier
            # for both infectious classes. Nonzero absolute values are not
            # supported because the two pre-control class-specific R values differ.
            if not math.isclose(args.fixed_postcontrol_r, 0.0, abs_tol=1e-12):
                raise ValueError("--fixed-postcontrol-r currently supports only 0.")
            control_multiplier = jnp.asarray(0.0)
        incubation_period = numpyro.sample(
            "incubation_period", dist.LogNormal(incubation_mu, incubation_sigma)
        )
        infectious_period = numpyro.sample(
            "infectious_period",
            dist.LogNormal(
                jnp.log(args.infectious_prior_median),
                args.infectious_prior_sigma,
            ),
        )
        reporting_rate = numpyro.sample(
            "reporting_rate",
            dist.Beta(args.reporting_prior_alpha, args.reporting_prior_beta),
        )
        overdispersion = numpyro.sample(
            "overdispersion", dist.Exponential(args.overdispersion_prior_rate)
        )

        r_effective_pre = (
            (1.0 - p_superspreader) * r_ordinary_pre
            + p_superspreader * r_superspreader_pre
        )
        numpyro.deterministic("R_superspreader_pre", r_superspreader_pre)
        numpyro.deterministic("R_ordinary_post", r_ordinary_pre * control_multiplier)
        numpyro.deterministic(
            "R_superspreader_post", r_superspreader_pre * control_multiplier
        )
        numpyro.deterministic("R_effective_pre", r_effective_pre)
        numpyro.deterministic(
            "R_effective_post", r_effective_pre * control_multiplier
        )

        mean_onsets, ordinary_path, super_path = expected_onsets(
            t_index,
            imported_series,
            r_ordinary_pre,
            r_superspreader_pre,
            p_superspreader,
            control_multiplier,
            incubation_period,
            infectious_period,
            reporting_rate,
        )
        numpyro.deterministic("mean_onsets", mean_onsets)
        numpyro.deterministic("I_ordinary_path", ordinary_path)
        numpyro.deterministic("I_superspreader_path", super_path)
        numpyro.deterministic("expected_total_onsets", jnp.sum(mean_onsets))
        numpyro.sample(
            "observed_onsets",
            dist.NegativeBinomial2(mean_onsets, 1.0 / (overdispersion + 1e-3)),
            obs=y,
        )

    kernel = NUTS(
        lambda: model(t, imported, y=y_obs),
        target_accept_prob=args.target_accept_prob,
        init_strategy=init_to_median,
        dense_mass=True,
    )
    mcmc = MCMC(
        kernel,
        num_warmup=args.warmup,
        num_samples=args.samples,
        num_chains=args.chains,
        progress_bar=False,
    )
    mcmc.run(jax.random.PRNGKey(args.seed))
    samples = mcmc.get_samples()
    grouped = mcmc.get_samples(group_by_chain=True)
    observed_log_likelihood = np.asarray(
        log_likelihood(
            model,
            samples,
            t,
            imported,
            y=y_obs,
        )["observed_onsets"]
    )
    waic_values, waic_pointwise = calculate_waic(observed_log_likelihood)
    waic_pointwise.insert(1, "date", dates)
    waic_pointwise.insert(0, "sweep_id", output_tag)

    sampled_names = ["R_ordinary_pre"]
    if not (
        args.fixed_p_superspreader is not None
        and math.isclose(args.fixed_p_superspreader, 0.0, abs_tol=1e-12)
    ):
        sampled_names.append("superspreader_excess_multiplier")
    if args.fixed_p_superspreader is None:
        sampled_names.append("p_superspreader")
    sampled_names.extend(
        [
            "incubation_period",
            "infectious_period",
            "reporting_rate",
            "overdispersion",
        ]
    )
    if args.fixed_postcontrol_r is None:
        sampled_names.insert(3, "control_multiplier")
    diag_frame = pd.DataFrame(
        [
            {
                "parameter": name,
                "r_hat": float(diagnostics.gelman_rubin(np.asarray(grouped[name]))),
                "ess_bulk": float(diagnostics.effective_sample_size(np.asarray(grouped[name]))),
            }
            for name in sampled_names
        ]
    )

    posterior = {name: samples[name] for name in sampled_names}
    predictive = Predictive(
        lambda: model(t, imported, y=None),
        posterior,
        return_sites=[
            "observed_onsets",
            "mean_onsets",
            "I_ordinary_path",
            "I_superspreader_path",
            "R_superspreader_pre",
            "R_ordinary_post",
            "R_superspreader_post",
            "R_effective_pre",
            "R_effective_post",
            "expected_total_onsets",
        ],
    )(jax.random.PRNGKey(args.seed + 1))

    projection_end = pd.Timestamp(args.fit_end_date) + pd.Timedelta(
        days=args.projection_days
    )
    full_projection_dates = pd.date_range(
        fit["date"].min(), projection_end, freq="D"
    )
    projection_t = jnp.arange(len(full_projection_dates), dtype=jnp.int32)
    projection_imported_np = np.concatenate(
        [
            imported_np,
            np.zeros(len(full_projection_dates) - len(imported_np), dtype=np.float32),
        ]
    )
    projection_imported = jnp.asarray(projection_imported_np)
    projection_predictive = Predictive(
        lambda: model(projection_t, projection_imported, y=None),
        posterior,
        return_sites=[
            "observed_onsets",
            "mean_onsets",
            "I_ordinary_path",
            "I_superspreader_path",
        ],
    )(jax.random.PRNGKey(args.seed + 2))

    derived = {
        name: np.asarray(predictive[name])
        for name in [
            "R_superspreader_pre",
            "R_ordinary_post",
            "R_superspreader_post",
            "R_effective_pre",
            "R_effective_post",
            "expected_total_onsets",
        ]
    }
    summary_arrays = {
        "R_ordinary_pre": np.asarray(samples["R_ordinary_pre"]),
        "R_superspreader_pre": derived["R_superspreader_pre"],
        "p_superspreader": (
            np.asarray(samples["p_superspreader"])
            if args.fixed_p_superspreader is None
            else np.full_like(
                np.asarray(samples["R_ordinary_pre"]),
                float(args.fixed_p_superspreader),
            )
        ),
        "control_multiplier": (
            np.asarray(samples["control_multiplier"])
            if args.fixed_postcontrol_r is None
            else np.zeros_like(np.asarray(samples["R_ordinary_pre"]))
        ),
        "R_ordinary_post": derived["R_ordinary_post"],
        "R_superspreader_post": derived["R_superspreader_post"],
        "R_effective_pre": derived["R_effective_pre"],
        "R_effective_post": derived["R_effective_post"],
        "incubation_period": np.asarray(samples["incubation_period"]),
        "infectious_period": np.asarray(samples["infectious_period"]),
        "reporting_rate": np.asarray(samples["reporting_rate"]),
        "overdispersion": np.asarray(samples["overdispersion"]),
        "expected_total_onsets": derived["expected_total_onsets"],
    }
    summary = pd.DataFrame(
        [common.numeric_summary(name, values) for name, values in summary_arrays.items()]
    )
    summary.insert(0, "scenario", SCENARIO)
    summary.insert(0, "population", args.population)
    summary.insert(0, "endpoint", args.endpoint)
    summary.insert(0, "sweep_id", output_tag)
    summary["fit_start_date"] = dates[0]
    summary["fit_end_date"] = args.fit_end_date
    summary["change_point"] = args.change_point
    summary["observed_local_cases"] = float(y_obs_np.sum())
    summary["postcontrol_r_assumption"] = (
        "estimated_shared_multiplier"
        if args.fixed_postcontrol_r is None
        else "fixed_zero_both_infectious_classes"
    )
    summary["superspreader_probability_assumption"] = probability_assumption
    summary["identifiability_note"] = identifiability_note

    observed_rep = np.asarray(predictive["observed_onsets"])
    mean_rep = np.asarray(predictive["mean_onsets"])
    cumulative_rep = np.cumsum(observed_rep, axis=1)
    ordinary_path = np.asarray(predictive["I_ordinary_path"])
    super_path = np.asarray(predictive["I_superspreader_path"])
    predictive_frame = pd.DataFrame(
        {
            "sweep_id": output_tag,
            "endpoint": args.endpoint,
            "population": args.population,
            "scenario": SCENARIO,
            "date": dates,
            "observed": y_obs_np,
            "posterior_expected_mean": mean_rep.mean(axis=0),
            "posterior_predictive_median": np.quantile(observed_rep, 0.5, axis=0),
            "posterior_predictive_q025": np.quantile(observed_rep, 0.025, axis=0),
            "posterior_predictive_q975": np.quantile(observed_rep, 0.975, axis=0),
            "predictive_cumulative_q025": np.quantile(cumulative_rep, 0.025, axis=0),
            "predictive_cumulative_q975": np.quantile(cumulative_rep, 0.975, axis=0),
            "I_ordinary_mean": ordinary_path.mean(axis=0),
            "I_superspreader_mean": super_path.mean(axis=0),
            "change_point": args.change_point,
            "fit_end_date": args.fit_end_date,
            "superspreader_probability_assumption": probability_assumption,
        }
    )

    future_mask = full_projection_dates > pd.Timestamp(args.fit_end_date)
    future_dates = full_projection_dates[future_mask]
    projection_observed_rep = np.asarray(projection_predictive["observed_onsets"])
    projection_mean_rep = np.asarray(projection_predictive["mean_onsets"])
    projection_ordinary_path = np.asarray(projection_predictive["I_ordinary_path"])
    projection_super_path = np.asarray(projection_predictive["I_superspreader_path"])
    onward_rep = projection_observed_rep[:, future_mask].sum(axis=1)
    onward_expected = projection_mean_rep[:, future_mask].sum(axis=1)
    projection_frame = pd.DataFrame(
        {
            "sweep_id": output_tag,
            "endpoint": args.endpoint,
            "population": args.population,
            "scenario": SCENARIO,
            "date": future_dates.strftime("%Y-%m-%d"),
            "posterior_expected_mean": projection_mean_rep[:, future_mask].mean(axis=0),
            "posterior_predictive_median": np.quantile(
                projection_observed_rep[:, future_mask], 0.5, axis=0
            ),
            "posterior_predictive_q025": np.quantile(
                projection_observed_rep[:, future_mask], 0.025, axis=0
            ),
            "posterior_predictive_q975": np.quantile(
                projection_observed_rep[:, future_mask], 0.975, axis=0
            ),
            "I_ordinary_mean": projection_ordinary_path[:, future_mask].mean(axis=0),
            "I_superspreader_mean": projection_super_path[:, future_mask].mean(axis=0),
            "projection_start_date": future_dates.min().date().isoformat(),
            "projection_end_date": future_dates.max().date().isoformat(),
            "postcontrol_r_assumption": (
                "estimated_shared_multiplier"
                if args.fixed_postcontrol_r is None
                else "fixed_zero_both_infectious_classes"
            ),
            "superspreader_probability_assumption": probability_assumption,
        }
    )
    projection_summary = pd.DataFrame(
        [
            {
                "sweep_id": output_tag,
                "endpoint": args.endpoint,
                "population": args.population,
                "scenario": SCENARIO,
                "projection_start_date": future_dates.min().date().isoformat(),
                "projection_end_date": future_dates.max().date().isoformat(),
                "projection_days": int(future_mask.sum()),
                "postcontrol_r_assumption": (
                    "estimated_shared_multiplier"
                    if args.fixed_postcontrol_r is None
                    else "fixed_zero_both_infectious_classes"
                ),
                "superspreader_probability_assumption": probability_assumption,
                "projected_onward_cases_median": float(np.quantile(onward_rep, 0.5)),
                "projected_onward_cases_q025": float(np.quantile(onward_rep, 0.025)),
                "projected_onward_cases_q975": float(np.quantile(onward_rep, 0.975)),
                "expected_onward_cases_median": float(
                    np.quantile(onward_expected, 0.5)
                ),
                "expected_onward_cases_q025": float(
                    np.quantile(onward_expected, 0.025)
                ),
                "expected_onward_cases_q975": float(
                    np.quantile(onward_expected, 0.975)
                ),
                "prob_zero_onward_cases": float(np.mean(onward_rep == 0)),
                "prob_one_or_more_onward_cases": float(np.mean(onward_rep >= 1)),
                "prob_five_or_more_onward_cases": float(np.mean(onward_rep >= 5)),
            }
        ]
    )

    correlation_data = pd.DataFrame(
        {
            "R_ordinary_pre": summary_arrays["R_ordinary_pre"].reshape(-1),
            "R_superspreader_pre": summary_arrays["R_superspreader_pre"].reshape(-1),
            "p_superspreader": summary_arrays["p_superspreader"].reshape(-1),
            "R_effective_pre": summary_arrays["R_effective_pre"].reshape(-1),
            "R_effective_post": summary_arrays["R_effective_post"].reshape(-1),
        }
    )
    correlation = correlation_data.corr().rename_axis("parameter").reset_index()

    summary_path = csv_output_dir / f"numpyro_seir_parameter_summary_{output_tag}.csv"
    predictive_path = csv_output_dir / f"numpyro_seir_posterior_predictive_{output_tag}.csv"
    diag_path = csv_output_dir / f"numpyro_seir_convergence_{output_tag}.csv"
    correlation_path = csv_output_dir / f"numpyro_seir_posterior_correlation_{output_tag}.csv"
    projection_path = csv_output_dir / f"numpyro_seir_projection_{output_tag}.csv"
    projection_summary_path = csv_output_dir / f"projection_summary_{output_tag}.csv"
    waic_path = csv_output_dir / f"waic_{output_tag}.csv"
    waic_pointwise_path = csv_output_dir / f"waic_pointwise_{output_tag}.csv"
    summary.to_csv(summary_path, index=False)
    predictive_frame.to_csv(predictive_path, index=False)
    diag_frame.to_csv(diag_path, index=False)
    correlation.to_csv(correlation_path, index=False)
    projection_frame.to_csv(projection_path, index=False)
    projection_summary.to_csv(projection_summary_path, index=False)
    pd.DataFrame(
        [
            {
                "sweep_id": output_tag,
                "superspreader_probability_assumption": probability_assumption,
                **waic_values,
            }
        ]
    ).to_csv(waic_path, index=False)
    waic_pointwise.to_csv(waic_pointwise_path, index=False)
    figure_paths = save_fit_figure(predictive_frame, summary, output_tag)

    values = summary.set_index("parameter")
    outputs = [
        summary_path,
        predictive_path,
        diag_path,
        correlation_path,
        projection_path,
        projection_summary_path,
        waic_path,
        waic_pointwise_path,
        *figure_paths,
    ]
    status = {
        "status": "complete",
        "scenario": SCENARIO,
        "fit_start_date": dates[0],
        "fit_end_date": args.fit_end_date,
        "incidence_path": str(
            (
                args.incidence_path
                if args.incidence_path.is_absolute()
                else ROOT / args.incidence_path
            ).relative_to(ROOT)
        ),
        "change_point": args.change_point,
        "postcontrol_r_assumption": (
            "estimated_shared_multiplier"
            if args.fixed_postcontrol_r is None
            else "fixed_zero_both_infectious_classes"
        ),
        "superspreader_probability_assumption": probability_assumption,
        "observed_local_cases": float(y_obs_np.sum()),
        "imported_cases": float(imported_np.sum()),
        "R_ordinary_pre_median": float(values.loc["R_ordinary_pre", "median"]),
        "R_superspreader_pre_median": float(values.loc["R_superspreader_pre", "median"]),
        "p_superspreader_median": float(values.loc["p_superspreader", "median"]),
        "R_effective_pre_median": float(values.loc["R_effective_pre", "median"]),
        "R_effective_post_median": float(values.loc["R_effective_post", "median"]),
        "projection_start_date": future_dates.min().date().isoformat(),
        "projection_end_date": future_dates.max().date().isoformat(),
        "prior_settings": {
            "R_ordinary_pre": (
                f"LogNormal(log({args.ordinary_r_prior_median:g}), "
                f"{args.ordinary_r_prior_sigma:g})"
            ),
            "control_multiplier": (
                f"Beta({args.control_prior_alpha:g}, {args.control_prior_beta:g})"
            ),
            "incubation_period": incubation_prior_description,
            "infectious_period": (
                f"LogNormal(log({args.infectious_prior_median:g}), "
                f"{args.infectious_prior_sigma:g})"
            ),
            "reporting_rate": (
                f"Beta({args.reporting_prior_alpha:g}, "
                f"{args.reporting_prior_beta:g})"
            ),
            "overdispersion": f"Exponential({args.overdispersion_prior_rate:g})",
        },
        "projected_onward_cases_median": float(
            projection_summary["projected_onward_cases_median"].iloc[0]
        ),
        "projected_onward_cases_q025": float(
            projection_summary["projected_onward_cases_q025"].iloc[0]
        ),
        "projected_onward_cases_q975": float(
            projection_summary["projected_onward_cases_q975"].iloc[0]
        ),
        "max_r_hat": float(diag_frame["r_hat"].max()),
        "min_ess_bulk": float(diag_frame["ess_bulk"].min()),
        **waic_values,
        "identifiability_note": identifiability_note,
        "output_directory": display_path(csv_output_dir),
        "outputs": [display_path(path) for path in outputs],
    }
    common.write_status(status, DIAG_DIR / f"numpyro_seir_status_{output_tag}.json")
    return status


def main() -> None:
    common.maybe_reexec_with_numpyro_python()
    args = parse_args()
    validate_args(args)
    ok, missing = common.dependency_status()
    if not ok:
        raise RuntimeError("Missing required packages: " + ", ".join(missing))
    status = run_fit(args)
    print(
        "Superspreader SEIR fit complete through {end}.\n"
        "  R ordinary pre: {ro:.2f}\n"
        "  R superspreader pre: {rs:.2f}\n"
        "  p superspreader: {p:.3f}\n"
        "  effective R pre/post: {repre:.2f} / {repost:.2f}\n"
        "  WAIC: {waic:.2f} (SE {se_waic:.2f})\n"
        "  max R-hat: {rhat:.3f}; min ESS: {ess:.0f}".format(
            end=status["fit_end_date"],
            ro=status["R_ordinary_pre_median"],
            rs=status["R_superspreader_pre_median"],
            p=status["p_superspreader_median"],
            repre=status["R_effective_pre_median"],
            repost=status["R_effective_post_median"],
            waic=status["waic"],
            se_waic=status["se_waic"],
            rhat=status["max_r_hat"],
            ess=status["min_ess_bulk"],
        )
    )


if __name__ == "__main__":
    main()
