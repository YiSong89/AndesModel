#!/usr/bin/env python3
"""Fit dependency-aware NumPyro SEIR scenario models for the cruise outbreak.

The script exits cleanly with a status JSON if JAX/NumPyro are unavailable, so
the rest of the analysis pipeline can still run reproducibly.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd

import common

ROOT = common.ROOT
TABLE_DIR = common.TABLE_DIR
DIAG_DIR = common.DIAG_DIR
DEFAULT_SOURCE_DATE = "2026-05-08"
DEFAULT_HORIZON_DAYS = 42


SCENARIOS = {
    "single_imported_human_transmission": {
        "use_human": True,
        "use_environment": False,
    },
    "multiple_preboarding_environmental_exposures": {
        "use_human": False,
        "use_environment": True,
    },
    "onboard_environmental_source": {
        "use_human": False,
        "use_environment": True,
    },
    "mixed_environmental_plus_human_transmission": {
        "use_human": True,
        "use_environment": True,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-id", default=None)
    parser.add_argument("--endpoint", default="local_confirmed_probable", choices=[
        "local_confirmed",
        "local_confirmed_probable",
    ])
    parser.add_argument("--population", type=int, default=181)
    parser.add_argument("--source-date", default=DEFAULT_SOURCE_DATE)
    parser.add_argument("--horizon-days", type=int, default=DEFAULT_HORIZON_DAYS)
    parser.add_argument("--change-point", default="2026-05-04")
    parser.add_argument(
        "--projection-start-date",
        default=None,
        help="First date included in onward projection totals. Defaults to the day after the control change point.",
    )
    parser.add_argument("--incubation-mean", type=float, default=18.0)
    parser.add_argument("--incubation-sd", type=float, default=7.0)
    parser.add_argument("--serial-interval-mean", type=float, default=18.0)
    parser.add_argument("--serial-interval-sd", type=float, default=7.0)
    parser.add_argument("--r-post-fixed", type=float, default=None)
    parser.add_argument("--estimate-r-post", action="store_true")
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--chains", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260509)
    parser.add_argument("--output-tag", default=None)
    parser.add_argument("--only-scenario", choices=sorted(SCENARIOS), default=None)
    parser.add_argument("--cumulative-fit-date", default=None)
    parser.add_argument(
        "--precontrol-only",
        action="store_true",
        help="Fit only dates before the change point and omit post-control R from the model.",
    )
    parser.add_argument(
        "--exclude-imported-cumulative",
        action="store_true",
        help="Exclude imported cases from draw-level cumulative fitted summaries.",
    )
    return parser.parse_args()


def load_incidence(
    endpoint: str,
    source_date: str,
    horizon_days: int,
    projection_start_date: str | None = None,
) -> pd.DataFrame:
    incidence = common.load_daily_incidence()
    source = pd.Timestamp(source_date)
    horizon_end = source + pd.Timedelta(days=horizon_days)
    projection_start = (
        pd.Timestamp(projection_start_date) if projection_start_date else source + pd.Timedelta(days=1)
    )
    keep = incidence[
        (incidence["date"] >= pd.Timestamp("2026-04-01"))
        & (incidence["date"] <= horizon_end)
    ].copy()
    keep["is_observed_fit_date"] = keep["date"].le(source)
    keep["is_projection_date"] = keep["date"].ge(projection_start) & keep["date"].le(horizon_end)
    keep["source_date"] = source.date().isoformat()
    keep["projection_start_date"] = projection_start.date().isoformat()
    keep["projection_horizon_end"] = horizon_end.date().isoformat()
    return keep


def summarize_samples(samples: Dict[str, np.ndarray], scenario: str) -> pd.DataFrame:
    rows = []
    for name, values in samples.items():
        array = np.asarray(values)
        if array.ndim > 1 and name != "expected_total_onsets":
            continue
        flat = array.reshape(-1)
        if not np.issubdtype(flat.dtype, np.number):
            continue
        rows.append({"scenario": scenario, **common.numeric_summary(name, flat)})
    return pd.DataFrame(rows)


def run_models(args: argparse.Namespace) -> None:
    import jax
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist
    from numpyro import handlers
    from numpyro.infer import MCMC, NUTS, Predictive

    if args.r_post_fixed is not None and args.estimate_r_post:
        raise ValueError("Use either --r-post-fixed or --estimate-r-post, not both.")
    if args.r_post_fixed is None and not args.estimate_r_post and not args.precontrol_only:
        args.r_post_fixed = 0.96

    projection_start_date = args.projection_start_date
    if projection_start_date is None:
        projection_start_date = (
            pd.Timestamp(args.change_point) + pd.Timedelta(days=1)
        ).date().isoformat()

    incidence = load_incidence(
        args.endpoint,
        args.source_date,
        args.horizon_days,
        projection_start_date=projection_start_date,
    )
    if args.precontrol_only:
        precontrol_end = pd.Timestamp(args.change_point)
        incidence = incidence[incidence["date"] < precontrol_end].copy()
        if incidence.empty:
            raise ValueError("No incidence dates remain before the change point.")
        incidence["is_observed_fit_date"] = True
        incidence["is_projection_date"] = False
    y_obs_np = incidence[args.endpoint].to_numpy(dtype=np.float32)
    imported_np = incidence["imported_confirmed_or_probable"].to_numpy(dtype=np.float32)
    dates = incidence["date"].dt.strftime("%Y-%m-%d").tolist()
    source_date = pd.Timestamp(args.source_date)
    horizon_end = source_date + pd.Timedelta(days=args.horizon_days)
    projection_start = pd.Timestamp(projection_start_date)
    future_mask_np = incidence["is_projection_date"].to_numpy(dtype=bool)
    change_idx = int(
        max(0, (pd.Timestamp(args.change_point) - incidence["date"].min()).days)
    )
    if args.precontrol_only:
        obs_mask_np = np.ones(len(incidence), dtype=bool)
    else:
        # Restrict likelihood to the pre-control window so R_pre and structural
        # parameters are identified independently of the (fixed) R_post. R_post
        # is then a forward-simulation knob, not a fit parameter.
        obs_mask_np = incidence["is_observed_fit_date"].to_numpy(dtype=bool).copy()
        obs_mask_np[change_idx:] = False
    incubation_mu, incubation_sigma = common.lognormal_mu_sigma(
        args.incubation_mean, args.incubation_sd
    )
    t = jnp.arange(len(y_obs_np), dtype=jnp.int32)
    y_obs = jnp.asarray(y_obs_np)
    imported = jnp.asarray(imported_np)
    obs_mask = jnp.asarray(obs_mask_np)

    def expected_seir_onsets(
        r_pre,
        r_post,
        incubation_period,
        infectious_period,
        reporting_rate,
        env_amp,
        env_center,
        env_width,
        use_human,
        use_environment,
    ):
        sigma = 1.0 / incubation_period
        gamma = 1.0 / infectious_period

        def step(carry, idx):
            s, e, i, r = carry
            r_effective = jnp.where(idx < change_idx, r_pre, r_post)
            beta = r_effective / infectious_period
            if use_human:
                human_exposure = beta * s * i / args.population
            else:
                human_exposure = jnp.asarray(0.0)
            if use_environment:
                env_curve = env_amp * jnp.exp(-0.5 * ((idx - env_center) / env_width) ** 2)
                env_exposure = env_curve * s / args.population
            else:
                env_exposure = jnp.asarray(0.0)
            new_exposed = jnp.minimum(s, human_exposure + env_exposure)
            new_onsets = sigma * e
            new_removed = gamma * i
            imported_infectious = imported[idx]
            s_next = jnp.maximum(s - new_exposed, 0.0)
            e_next = jnp.maximum(e + new_exposed - new_onsets, 0.0)
            i_next = jnp.maximum(i + new_onsets + imported_infectious - new_removed, 0.0)
            r_next = jnp.maximum(r + new_removed, 0.0)
            return (s_next, e_next, i_next, r_next), reporting_rate * new_onsets

        init_state = (
            jnp.asarray(float(args.population)),
            jnp.asarray(0.0),
            jnp.asarray(0.0),  # index seeded via imported[idx] on its onset date
            jnp.asarray(0.0),
        )
        _, expected = jax.lax.scan(step, init_state, t)
        return jnp.clip(expected, 1e-6, None)

    def model(use_human: bool, use_environment: bool, y=None):
        if use_human:
            r_pre = numpyro.sample("R_pre", dist.LogNormal(jnp.log(2.12), 0.75))
            if args.precontrol_only:
                r_post = r_pre
            elif args.estimate_r_post:
                r_post = numpyro.sample("R_post", dist.LogNormal(jnp.log(0.96), 0.75))
            else:
                r_post = jnp.asarray(float(args.r_post_fixed))
                numpyro.deterministic("R_post", r_post)
            numpyro.deterministic("R_2026", r_pre)
        else:
            r_pre = jnp.asarray(0.0)
            r_post = jnp.asarray(0.0)
            numpyro.deterministic("R_pre", r_pre)
            if not args.precontrol_only:
                numpyro.deterministic("R_post", r_post)
        incubation_period = numpyro.sample(
            "incubation_period", dist.LogNormal(incubation_mu, incubation_sigma)
        )
        infectious_period = numpyro.sample("infectious_period", dist.LogNormal(jnp.log(7.0), 0.35))
        reporting_rate = numpyro.sample("reporting_rate", dist.Beta(20.0, 1.5))
        if use_environment:
            env_amp = numpyro.sample("environmental_exposure_amplitude", dist.HalfNormal(8.0))
            env_center = numpyro.sample("environmental_exposure_center_day", dist.Uniform(0.0, float(len(y_obs_np) - 1)))
            env_width = numpyro.sample("environmental_exposure_width_days", dist.LogNormal(jnp.log(4.0), 0.5))
        else:
            env_amp = jnp.asarray(0.0)
            env_center = jnp.asarray(0.0)
            env_width = jnp.asarray(1.0)
        overdispersion = numpyro.sample("overdispersion", dist.Exponential(1.0))

        mean_onsets = expected_seir_onsets(
            r_pre,
            r_post,
            incubation_period,
            infectious_period,
            reporting_rate,
            env_amp,
            env_center,
            env_width,
            use_human,
            use_environment,
        )
        concentration = 1.0 / jnp.square(overdispersion + 1e-6)
        numpyro.deterministic("mean_onsets", mean_onsets)
        with handlers.mask(mask=obs_mask):
            numpyro.sample(
                "observed_onsets",
                dist.NegativeBinomial2(mean_onsets, concentration),
                obs=y,
            )
        numpyro.deterministic("expected_total_onsets", jnp.sum(mean_onsets))

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    summaries = []
    predictive_rows = []
    output_tag = args.output_tag or args.sweep_id or f"{args.endpoint}_N{args.population}"
    summary_path = TABLE_DIR / f"numpyro_seir_parameter_summary_{output_tag}.csv"
    predictive_path = TABLE_DIR / f"numpyro_seir_posterior_predictive_{output_tag}.csv"
    projection_path = TABLE_DIR / f"projection_summary_{args.horizon_days}d_{output_tag}.csv"
    cumulative_path = TABLE_DIR / f"numpyro_seir_cumulative_fit_summary_{output_tag}.csv"
    status_path = DIAG_DIR / f"numpyro_seir_status_{output_tag}.json"
    projection_rows = []
    cumulative_rows = []
    cumulative_fit_date = (
        pd.Timestamp(args.cumulative_fit_date) if args.cumulative_fit_date else None
    )
    cumulative_mask_np = None
    imported_cumulative = 0.0
    observed_secondary_cumulative = 0.0
    observed_cumulative = 0.0
    likelihood_end_date = None
    through_date_in_likelihood = False
    if cumulative_fit_date is not None:
        if cumulative_fit_date < incidence["date"].min():
            raise ValueError(
                "cumulative fit date must fall within the modeled incidence date range."
            )
        if cumulative_fit_date > incidence["date"].max() and not args.precontrol_only:
            raise ValueError(
                "cumulative fit date must fall within the modeled incidence date range."
            )
        cumulative_mask_np = incidence["date"].le(cumulative_fit_date).to_numpy(dtype=bool)
        imported_cumulative = 0.0
        if not args.exclude_imported_cumulative:
            imported_cumulative = float(imported_np[cumulative_mask_np].sum())
        observed_secondary_cumulative = float(y_obs_np[cumulative_mask_np].sum())
        observed_cumulative = observed_secondary_cumulative + imported_cumulative
        likelihood_dates = incidence.loc[obs_mask_np & cumulative_mask_np, "date"]
        if not likelihood_dates.empty:
            likelihood_end_date = likelihood_dates.max().date().isoformat()
        matching_date = incidence["date"].eq(cumulative_fit_date).to_numpy(dtype=bool)
        through_date_in_likelihood = bool(np.any(obs_mask_np & matching_date))

    scenario_items = list(SCENARIOS.items())
    if args.only_scenario:
        scenario_items = [(args.only_scenario, SCENARIOS[args.only_scenario])]

    for scenario_i, (scenario, config) in enumerate(scenario_items):
        kernel = NUTS(lambda: model(**config, y=y_obs))
        mcmc = MCMC(
            kernel,
            num_warmup=args.warmup,
            num_samples=args.samples,
            num_chains=args.chains,
            progress_bar=False,
        )
        rng_key = jax.random.PRNGKey(args.seed + scenario_i)
        mcmc.run(rng_key)
        samples = mcmc.get_samples()
        summaries.append(summarize_samples(samples, scenario))

        exclude_predictive_sites = {"expected_total_onsets", "mean_onsets", "R_2026"}
        if not config["use_human"]:
            exclude_predictive_sites.update({"R_pre", "R_post"})
        elif not args.estimate_r_post:
            exclude_predictive_sites.add("R_post")
        posterior_samples = {
            name: values
            for name, values in samples.items()
            if name not in exclude_predictive_sites
        }
        predictive = Predictive(
            lambda: model(**config, y=None),
            posterior_samples,
            return_sites=["observed_onsets", "mean_onsets"],
        )(rng_key)
        observed_rep = np.asarray(predictive["observed_onsets"])
        mean_onsets_rep = np.asarray(predictive["mean_onsets"])
        median_rep = np.quantile(observed_rep, 0.5, axis=0)
        lower_rep = np.quantile(observed_rep, 0.025, axis=0)
        upper_rep = np.quantile(observed_rep, 0.975, axis=0)
        mean_rep = mean_onsets_rep.mean(axis=0)
        for i, date in enumerate(dates):
            predictive_rows.append(
                {
                    "scenario": scenario,
                    "date": date,
                    "observed": float(y_obs_np[i]),
                    "posterior_predictive_median": float(median_rep[i]),
                    "posterior_predictive_q025": float(lower_rep[i]),
                    "posterior_predictive_q975": float(upper_rep[i]),
                    "posterior_predictive_mean": float(mean_rep[i]),
                    "is_observed_fit_date": bool(obs_mask_np[i]),
                    "is_projection_date": bool(future_mask_np[i]),
                    "source_date": source_date.date().isoformat(),
                    "projection_start_date": projection_start.date().isoformat(),
                    "projection_horizon_end": horizon_end.date().isoformat(),
                    "change_point": args.change_point,
                    "incubation_mean": args.incubation_mean,
                    "incubation_sd": args.incubation_sd,
                    "serial_interval_mean": args.serial_interval_mean,
                    "serial_interval_sd": args.serial_interval_sd,
                    "post_control_assumption": (
                        "none_precontrol_only"
                        if args.precontrol_only
                        else "estimated_prior_0.96"
                        if args.estimate_r_post
                        else f"fixed_{args.r_post_fixed:.2f}"
                    ),
                }
            )
        onward = observed_rep[:, future_mask_np].sum(axis=1)
        projection_rows.append(
            {
                "sweep_id": output_tag,
                "endpoint": args.endpoint,
                "population": args.population,
                "scenario": scenario,
                "source_date": source_date.date().isoformat(),
                "projection_start_date": projection_start.date().isoformat(),
                "projection_horizon_end": horizon_end.date().isoformat(),
                "projection_horizon_days": args.horizon_days,
                "projection_window_days": int(future_mask_np.sum()),
                "change_point": args.change_point,
                "incubation_mean": args.incubation_mean,
                "incubation_sd": args.incubation_sd,
                "serial_interval_mean": args.serial_interval_mean,
                "serial_interval_sd": args.serial_interval_sd,
                "post_control_assumption": (
                    "none_precontrol_only"
                    if args.precontrol_only
                    else "estimated_prior_0.96"
                    if args.estimate_r_post
                    else f"fixed_{args.r_post_fixed:.2f}"
                ),
                "r_post_fixed": (
                    np.nan if args.precontrol_only or args.estimate_r_post else args.r_post_fixed
                ),
                "estimate_r_post": bool(args.estimate_r_post),
                "precontrol_only": bool(args.precontrol_only),
                "projected_onward_cases_median": float(np.quantile(onward, 0.5)),
                "projected_onward_cases_q025": float(np.quantile(onward, 0.025)),
                "projected_onward_cases_q975": float(np.quantile(onward, 0.975)),
                "prob_zero_onward_cases": float(np.mean(onward == 0)),
                "prob_one_or_more_onward_cases": float(np.mean(onward >= 1)),
                "prob_five_or_more_onward_cases": float(np.mean(onward >= 5)),
            }
        )
        if cumulative_mask_np is not None:
            expected_secondary = mean_onsets_rep[:, cumulative_mask_np].sum(axis=1)
            expected_cumulative = expected_secondary + imported_cumulative
            predictive_secondary = observed_rep[:, cumulative_mask_np].sum(axis=1)
            predictive_cumulative = predictive_secondary + imported_cumulative
            cumulative_rows.append(
                {
                    "sweep_id": output_tag,
                    "endpoint": args.endpoint,
                    "population": args.population,
                    "scenario": scenario,
                    "source_date": source_date.date().isoformat(),
                    "projection_start_date": projection_start.date().isoformat(),
                    "projection_horizon_end": horizon_end.date().isoformat(),
                    "change_point": args.change_point,
                    "cumulative_through_date": cumulative_fit_date.date().isoformat(),
                    "likelihood_fit_end_date": likelihood_end_date,
                    "through_date_in_likelihood": through_date_in_likelihood,
                    "include_imported": not args.exclude_imported_cumulative,
                    "imported_cases": imported_cumulative,
                    "observed_secondary_cases": observed_secondary_cumulative,
                    "observed_cumulative_cases": observed_cumulative,
                    "expected_secondary_median": float(np.quantile(expected_secondary, 0.5)),
                    "expected_secondary_q025": float(np.quantile(expected_secondary, 0.025)),
                    "expected_secondary_q975": float(np.quantile(expected_secondary, 0.975)),
                    "expected_secondary_mean": float(np.mean(expected_secondary)),
                    "expected_cumulative_median": float(np.quantile(expected_cumulative, 0.5)),
                    "expected_cumulative_q025": float(np.quantile(expected_cumulative, 0.025)),
                    "expected_cumulative_q975": float(np.quantile(expected_cumulative, 0.975)),
                    "expected_cumulative_mean": float(np.mean(expected_cumulative)),
                    "posterior_predictive_secondary_median": float(
                        np.quantile(predictive_secondary, 0.5)
                    ),
                    "posterior_predictive_secondary_q025": float(
                        np.quantile(predictive_secondary, 0.025)
                    ),
                    "posterior_predictive_secondary_q975": float(
                        np.quantile(predictive_secondary, 0.975)
                    ),
                    "posterior_predictive_secondary_mean": float(np.mean(predictive_secondary)),
                    "posterior_predictive_cumulative_median": float(
                        np.quantile(predictive_cumulative, 0.5)
                    ),
                    "posterior_predictive_cumulative_q025": float(
                        np.quantile(predictive_cumulative, 0.025)
                    ),
                    "posterior_predictive_cumulative_q975": float(
                        np.quantile(predictive_cumulative, 0.975)
                    ),
                    "posterior_predictive_cumulative_mean": float(
                        np.mean(predictive_cumulative)
                    ),
                }
            )

    summary = pd.concat(summaries, ignore_index=True)
    summary.insert(0, "population", args.population)
    summary.insert(0, "endpoint", args.endpoint)
    summary.insert(0, "sweep_id", output_tag)
    summary["source_date"] = source_date.date().isoformat()
    summary["projection_start_date"] = projection_start.date().isoformat()
    summary["projection_horizon_end"] = horizon_end.date().isoformat()
    summary["change_point"] = args.change_point
    summary["incubation_mean"] = args.incubation_mean
    summary["incubation_sd"] = args.incubation_sd
    summary["serial_interval_mean"] = args.serial_interval_mean
    summary["serial_interval_sd"] = args.serial_interval_sd
    summary["post_control_assumption"] = (
        "none_precontrol_only"
        if args.precontrol_only
        else "estimated_prior_0.96"
        if args.estimate_r_post
        else f"fixed_{args.r_post_fixed:.2f}"
    )
    summary["r_post_fixed"] = (
        np.nan if args.precontrol_only or args.estimate_r_post else args.r_post_fixed
    )
    summary["estimate_r_post"] = bool(args.estimate_r_post)
    summary["precontrol_only"] = bool(args.precontrol_only)
    predictive = pd.DataFrame(predictive_rows)
    predictive.insert(0, "population", args.population)
    predictive.insert(0, "endpoint", args.endpoint)
    predictive.insert(0, "sweep_id", output_tag)
    projection_summary = pd.DataFrame(projection_rows)
    cumulative_summary = pd.DataFrame(cumulative_rows)

    summary.to_csv(summary_path, index=False)
    predictive.to_csv(predictive_path, index=False)
    projection_summary.to_csv(projection_path, index=False)
    if not cumulative_summary.empty:
        cumulative_summary.to_csv(cumulative_path, index=False)
    if args.endpoint == "local_confirmed" and args.population == 181 and args.output_tag is None and args.sweep_id is None:
        summary.to_csv(TABLE_DIR / "numpyro_seir_parameter_summary.csv", index=False)
        predictive.to_csv(TABLE_DIR / "numpyro_seir_posterior_predictive.csv", index=False)

    status = {
        "status": "complete",
        "endpoint": args.endpoint,
        "population": args.population,
        "source_date": source_date.date().isoformat(),
        "projection_start_date": projection_start.date().isoformat(),
        "projection_horizon_end": horizon_end.date().isoformat(),
        "change_point": args.change_point,
        "post_control_assumption": (
            "none_precontrol_only"
            if args.precontrol_only
            else "estimated_prior_0.96"
            if args.estimate_r_post
            else f"fixed_{args.r_post_fixed:.2f}"
        ),
        "precontrol_only": bool(args.precontrol_only),
        "scenarios": list(SCENARIOS),
        "outputs": [
            str(summary_path.relative_to(ROOT)),
            str(predictive_path.relative_to(ROOT)),
            str(projection_path.relative_to(ROOT)),
        ]
        + ([str(cumulative_path.relative_to(ROOT))] if not cumulative_summary.empty else []),
    }
    common.write_status(status, status_path)
    if args.endpoint == "local_confirmed" and args.population == 181 and args.output_tag is None and args.sweep_id is None:
        common.write_status(
            {
                "status": "complete",
                "endpoint": args.endpoint,
                "population": args.population,
                "source_date": source_date.date().isoformat(),
                "projection_start_date": projection_start.date().isoformat(),
                "projection_horizon_end": horizon_end.date().isoformat(),
                "change_point": args.change_point,
                "post_control_assumption": (
                    "none_precontrol_only"
                    if args.precontrol_only
                    else "estimated_prior_0.96"
                    if args.estimate_r_post
                    else f"fixed_{args.r_post_fixed:.2f}"
                ),
                "precontrol_only": bool(args.precontrol_only),
                "scenarios": list(SCENARIOS),
                "outputs": [
                    "results/tables/numpyro_seir_parameter_summary.csv",
                    "results/tables/numpyro_seir_posterior_predictive.csv",
                    str(projection_path.relative_to(ROOT)),
                ],
            },
            DIAG_DIR / "numpyro_seir_status.json",
        )


def main() -> None:
    args = parse_args()
    ok, missing = common.dependency_status()
    if not ok:
        common.write_status(
            {
                "status": "skipped",
                "reason": "missing Python package(s)",
                "missing_dependencies": missing,
                "install_hint": "Install compatible jax, numpyro, and arviz packages, then rerun 01_run_numpyro_seir.py.",
                "sweep_id": args.sweep_id,
                "endpoint": args.endpoint,
                "population": args.population,
                "source_date": args.source_date,
                "projection_start_date": (
                    args.projection_start_date
                    or (
                        pd.Timestamp(args.change_point) + pd.Timedelta(days=1)
                    ).date().isoformat()
                ),
                "projection_horizon_end": (
                    pd.Timestamp(args.source_date) + pd.Timedelta(days=args.horizon_days)
                ).date().isoformat(),
                "change_point": args.change_point,
            },
            DIAG_DIR / "numpyro_seir_status.json",
        )
        print("NumPyro SEIR skipped; missing package(s): " + ", ".join(missing))
        return

    run_models(args)
    print("NumPyro SEIR outputs written to results/tables.")


if __name__ == "__main__":
    main()
