"""Helpers for Homework 3: AFT survival models and customer lifetime value (CLV) on the telco data.

`survival_analysis.ipynb` walks through the analysis and holds the report. This module keeps the reusable
pieces out of the notebook: data preparation, model fitting and comparison, variable selection, CLV and
churn probabilities, and the figures.
"""
from __future__ import annotations

from pathlib import Path

import autograd.numpy as anp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import (GeneralizedGammaRegressionFitter, KaplanMeierFitter, LogLogisticAFTFitter,
                       LogNormalAFTFitter, WeibullAFTFitter)
from lifelines.fitters import ParametricRegressionFitter
from lifelines.utils import concordance_index
from matplotlib.ticker import FuncFormatter, PercentFormatter
from scipy import stats

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "data" / "telco.csv"
OUTPUT_DIR = HERE / "output"

DURATION = "tenure"  # months with the company
EVENT = "churned"    # 1 = churned (event observed), 0 = still a subscriber (censored)

# Baseline level of each categorical variable: every coefficient compares a level with this one.
REFERENCE_LEVELS = {
    "region": "Zone 1",
    "marital": "Unmarried",
    "ed": "Did not complete high school",
    "retire": "No",
    "gender": "Female",
    "voice": "No",
    "internet": "No",
    "forward": "No",
    "custcat": "Basic service",
}
NUMERIC = ["age", "address", "income"]
VARIABLES = NUMERIC + list(REFERENCE_LEVELS)

# Built-in lifelines AFT fitters first, then the two extra AFT families (see `fit_aft`).
MODEL_NAMES = ["Exponential", "Weibull", "LogNormal", "LogLogistic", "GeneralizedGamma"]


# --------------------------------------------------------------------------------------------- data
def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the telco data and add the 0/1 event column `churned`."""
    df = pd.read_csv(path)
    df[EVENT] = (df["churn"] == "Yes").astype(int)
    return df


def encode(df: pd.DataFrame, variables: list[str] = VARIABLES) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """One-hot encode the categorical variables, dropping each reference level.

    Returns the design matrix, with the duration and event columns appended, and a map from each variable to
    its column(s), so that a categorical variable can be tested or dropped as one block.
    """
    columns: dict[str, pd.Series] = {}
    groups: dict[str, list[str]] = {}
    for var in variables:
        if var not in REFERENCE_LEVELS:
            columns[var] = df[var]
            groups[var] = [var]
            continue
        levels = sorted(level for level in df[var].unique() if level != REFERENCE_LEVELS[var])
        groups[var] = [f"{var}_{level}" for level in levels]
        for level, column in zip(levels, groups[var]):
            columns[column] = (df[var] == level).astype(int)
    design = pd.DataFrame(columns, index=df.index)
    design[DURATION] = df[DURATION]
    design[EVENT] = df[EVENT]
    return design, groups


def columns_of(groups: dict[str, list[str]], variables) -> list[str]:
    """Design-matrix columns of the given variables."""
    return [column for var in variables for column in groups[var]]


# --------------------------------------------------------------------------------------------- models
class ExponentialAFTFitter(ParametricRegressionFitter):
    """Exponential AFT model: S(t | x) = exp(-t / lambda(x)), lambda(x) = exp(x'beta).

    This is the Weibull AFT model with its shape fixed at rho = 1, so the hazard is constant over time.
    lifelines has no built-in exponential regression, so it is written as a custom parametric model.
    """

    _fitted_parameter_names = ["lambda_"]

    def _cumulative_hazard(self, params, T, Xs):
        return T / anp.exp(anp.dot(Xs["lambda_"], params["lambda_"]))


def fit_aft(name: str, design: pd.DataFrame, columns: list[str]):
    """Fit one AFT model on `columns` of the design matrix.

    In every model the covariates act on the location parameter only (lambda_, mu_ or alpha_), so
    exp(coefficient) is a time ratio. The Generalized Gamma model nests Weibull (lambda = 1), LogNormal
    (lambda = 0) and Exponential (lambda = sigma = 1).
    """
    data = design[columns + [DURATION, EVENT]]
    builtin = {"Weibull": WeibullAFTFitter, "LogNormal": LogNormalAFTFitter, "LogLogistic": LogLogisticAFTFitter}
    if name in builtin:
        return builtin[name]().fit(data, DURATION, EVENT)
    data = data.assign(Intercept=1.0)
    location = columns + ["Intercept"]
    if name == "Exponential":
        return ExponentialAFTFitter().fit(data, DURATION, EVENT, regressors={"lambda_": location})
    if name == "GeneralizedGamma":
        regressors = {"mu_": location, "sigma_": ["Intercept"], "lambda_": ["Intercept"]}
        return GeneralizedGammaRegressionFitter().fit(data, DURATION, EVENT, regressors=regressors)
    raise ValueError(f"unknown model {name!r}")


def fit_all(design: pd.DataFrame, columns: list[str], names: list[str] = MODEL_NAMES) -> dict:
    """Fit every AFT distribution on the same columns."""
    return {name: fit_aft(name, design, columns) for name in names}


def _with_intercept(design: pd.DataFrame) -> pd.DataFrame:
    # The custom models need an explicit Intercept column; the built-in ones ignore extra columns.
    return design.assign(Intercept=1.0)


def location_parameter(model) -> str:
    """Name of the parameter that carries the covariates (lambda_, mu_ or alpha_, depending on the model)."""
    return model.params_.index.get_level_values(0).value_counts().idxmax()


def time_ratios(model) -> pd.DataFrame:
    """exp(coefficient) of each covariate with its 95% CI and p-value. A time ratio above 1 means a longer life."""
    summary = model.summary.loc[location_parameter(model)].drop("Intercept")
    return pd.DataFrame({
        "coef": summary["coef"],
        "time ratio": summary["exp(coef)"],
        "lower 95%": summary["exp(coef) lower 95%"],
        "upper 95%": summary["exp(coef) upper 95%"],
        "p": summary["p"],
    })


def average_survival(model, design: pd.DataFrame, times) -> pd.Series:
    """Mean of the subscribers' predicted survival curves, the model's counterpart of Kaplan-Meier."""
    return model.predict_survival_function(_with_intercept(design), times=times).mean(axis=1)


def kaplan_meier(design: pd.DataFrame) -> KaplanMeierFitter:
    return KaplanMeierFitter(label="Kaplan-Meier").fit(design[DURATION], design[EVENT])


def concordance(model, design: pd.DataFrame) -> float:
    """Harrell's C: share of comparable pairs where the subscriber who churned first had the shorter predicted life.

    For an AFT model the predicted lifetime grows with the linear predictor of the location parameter, so the
    linear predictor is the score. This also works for the custom models, which lifelines does not score.
    """
    beta = model.params_.loc[location_parameter(model)]
    score = _with_intercept(design)[beta.index].to_numpy(dtype=float) @ beta.to_numpy()
    return concordance_index(design[DURATION], score, design[EVENT])


def compare_models(models: dict, design: pd.DataFrame, observed: int = 72) -> pd.DataFrame:
    """Fit statistics of each model, best AIC first.

    BIC is computed by hand as -2 log L + k ln(n) with n = number of subscribers (lifelines' `BIC_` uses a
    different penalty). The Kaplan-Meier column is the mean absolute gap, over months 0..`observed`, between
    Kaplan-Meier and the model's average survival curve.
    """
    months = np.arange(0, observed + 1)
    km_curve = kaplan_meier(design).survival_function_at_times(months).to_numpy()
    rows = {}
    for name, model in models.items():
        k, loglik = len(model.params_), model.log_likelihood_
        curve = average_survival(model, design, np.arange(0, 121))
        rows[name] = {
            "parameters": k,
            "log-likelihood": loglik,
            "AIC": -2 * loglik + 2 * k,
            "BIC": -2 * loglik + k * np.log(len(design)),
            "concordance": concordance(model, design),
            "gap to KM (0-72 m)": np.abs(curve.loc[months].to_numpy() - km_curve).mean(),
            "S(72)": curve.loc[72],
            "S(120)": curve.loc[120],
        }
    table = pd.DataFrame(rows).T.sort_values("AIC")
    table.insert(3, "ΔAIC", table["AIC"] - table["AIC"].min())
    table.insert(5, "ΔBIC", table["BIC"] - table["BIC"].min())
    table["parameters"] = table["parameters"].astype(int)
    return table


def lr_test(restricted, general, df: int) -> tuple[float, float]:
    """Likelihood-ratio test of a restricted model nested in a general one. Returns (statistic, p-value)."""
    statistic = 2 * (general.log_likelihood_ - restricted.log_likelihood_)
    return statistic, stats.chi2.sf(statistic, df)


def backward_elimination(name: str, design: pd.DataFrame, groups: dict[str, list[str]], alpha: float = 0.05):
    """Drop the least significant variable, refit, and repeat until every variable left is significant.

    Each variable is tested as a whole with a likelihood-ratio test (all its dummy columns at once), so a
    categorical variable such as `ed` or `custcat` stays or goes as one block.

    Returns the kept variables, the step-by-step log, and the LR p-value of each kept variable in the final fit.
    """
    kept, log = list(groups), []
    while kept:
        full = fit_aft(name, design, columns_of(groups, kept))
        pvalues = {}
        for var in kept:
            reduced = fit_aft(name, design, columns_of(groups, [v for v in kept if v != var]))
            pvalues[var] = lr_test(reduced, full, df=len(groups[var]))[1]
        worst = max(pvalues, key=pvalues.get)
        significant = pvalues[worst] < alpha
        log.append({"variables in model": len(kept), "AIC": full.AIC_, "least significant": worst,
                    "LR p-value": pvalues[worst],
                    "decision": "all significant, stop" if significant else f"drop {worst}"})
        if significant:
            steps = pd.DataFrame(log, index=pd.RangeIndex(1, len(log) + 1, name="step"))
            return kept, steps, pd.Series(pvalues, name="LR p-value").sort_values()
        kept.remove(worst)
    return kept, pd.DataFrame(log), pd.Series(dtype=float, name="LR p-value")


# --------------------------------------------------------------------------------------------- CLV
def clv(model, design: pd.DataFrame, monthly_margin: float, annual_discount_rate: float, horizon_months: int,
        conditional_after=None) -> pd.Series:
    """Customer lifetime value with the slides' formula:

        CLV_i = margin * sum_{t=1..H} S_i(t) / (1 + r/12)^(t-1)

    S_i(t) is the model's probability that subscriber i is still a subscriber in month t, and r is the annual
    discount rate, applied monthly. Pass the current tenure as `conditional_after` to condition S_i on the
    months already survived. The result is then the *remaining* value, counted from today.
    """
    months = np.arange(1, horizon_months + 1)
    if conditional_after is not None:
        conditional_after = np.asarray(conditional_after)
    survival = model.predict_survival_function(_with_intercept(design), times=months,
                                               conditional_after=conditional_after)
    discount = (1 + annual_discount_rate / 12) ** (months - 1)
    return monthly_margin * survival.div(discount, axis=0).sum(axis=0)


def churn_probability(model, design: pd.DataFrame, months: int = 12, conditional_after=None) -> pd.Series:
    """Probability of churning within `months`: from sign-up, or from today when `conditional_after` is the tenure."""
    if conditional_after is not None:
        conditional_after = np.asarray(conditional_after)
    survival = model.predict_survival_function(_with_intercept(design), times=[months],
                                               conditional_after=conditional_after)
    return 1 - survival.iloc[0]


def add_bands(df: pd.DataFrame) -> pd.DataFrame:
    """Add banded versions of the numeric variables for segment tables."""
    out = df.copy()
    out["age band"] = pd.cut(out["age"], [17, 29, 39, 49, 59, 120], labels=["18-29", "30-39", "40-49", "50-59", "60+"])
    out["address band"] = pd.cut(out["address"], [-1, 2, 5, 10, 20, 100],
                                 labels=["0-2 yrs", "3-5 yrs", "6-10 yrs", "11-20 yrs", "21+ yrs"])
    out["income band"] = pd.qcut(out["income"], 4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"])
    out["tenure band"] = pd.cut(out[DURATION], [0, 12, 24, 48, 72],
                                labels=["0-12 m", "13-24 m", "25-48 m", "49-72 m"])
    return out


def segment_table(df: pd.DataFrame, segment, value: str = "CLV") -> pd.DataFrame:
    """Size, mean and median `value`, share of the total, and churn so far, per level of `segment`."""
    grouped = df.groupby(segment, observed=True)
    return pd.DataFrame({
        "subscribers": grouped.size(),
        f"mean {value}": grouped[value].mean(),
        f"median {value}": grouped[value].median(),
        f"share of total {value}": grouped[value].sum() / df[value].sum(),
        "churned so far": grouped[EVENT].mean(),
    })


# --------------------------------------------------------------------------------------------- figures
# Fixed categorical order (each model keeps its color in every figure) and recessive chart chrome.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MODEL_COLORS = dict(zip(MODEL_NAMES, PALETTE))
INK, INK_2, GRID, AXIS, SHADE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f2f2f2"
DASH = (0, (6, 4))
DOLLARS = FuncFormatter(lambda x, _: f"${x:,.0f}")


def use_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.size": 10, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
        "axes.titlecolor": INK, "axes.labelcolor": INK_2, "axes.labelsize": 10,
        "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "legend.frameon": False, "legend.fontsize": 9, "legend.labelcolor": INK,
        "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    })


def _save(fig, path) -> None:
    if path is not None:
        fig.savefig(path)


def _extrapolation_zone(ax, start, end, label) -> None:
    ax.axvspan(start, end, color=SHADE, lw=0, zorder=0)
    ax.text(start + (end - start) * 0.03, 0.97, label, transform=ax.get_xaxis_transform(), va="top", ha="left",
            fontsize=8.5, color=INK_2)


def plot_survival_curves(models: dict, design: pd.DataFrame, final: str | None = None, horizon: int = 120,
                         observed: int = 72, path=None):
    """One plot with every model's average survival curve against the Kaplan-Meier estimate."""
    times = np.arange(0, horizon + 1)
    km = kaplan_meier(design)
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    _extrapolation_zone(ax, observed, horizon, "Extrapolation:\nno tenure in the data\nis longer than 72 months")
    ci = km.confidence_interval_
    ax.fill_between(ci.index, ci.iloc[:, 0], ci.iloc[:, 1], step="post", color=INK, alpha=0.08, lw=0,
                    label="Kaplan-Meier 95% CI")
    ax.step(km.timeline, km.survival_function_.iloc[:, 0], where="post", color=INK, lw=2,
            label="Kaplan-Meier (observed)")
    for name, model in models.items():
        label = f"{name} (chosen)" if name == final else name
        ax.plot(times, average_survival(model, design, times), color=MODEL_COLORS[name], lw=2, label=label)
    ax.set(xlim=(0, horizon), ylim=(0.3, 1.0), xticks=np.arange(0, horizon + 1, 12),
           xlabel="Tenure (months)", ylabel="Share of subscribers still active")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_title("AFT models vs. Kaplan-Meier: average predicted survival of the 1,000 subscribers")
    ax.legend(loc="lower left", ncol=2)
    _save(fig, path)
    return fig


def annual_churn(curve: pd.Series, years: int) -> np.ndarray:
    """Churn rate within each year of tenure, 1 - S(12y) / S(12(y-1)), from a survival curve indexed by month."""
    s = curve.loc[[12 * y for y in range(years + 1)]].to_numpy()
    return 1 - s[1:] / s[:-1]


def plot_annual_churn(models: dict, design: pd.DataFrame, final: str | None = None, years: int = 10,
                      observed_years: int = 6, path=None):
    """Churn rate in each year of tenure: Kaplan-Meier (years 1-6) against each model (years 1-10)."""
    months = np.arange(0, 12 * years + 1, 12)
    x = np.arange(1, years + 1)
    km = kaplan_meier(design).survival_function_at_times(months[: observed_years + 1])
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    _extrapolation_zone(ax, observed_years + 0.5, years + 0.5, "Extrapolation")
    for name, model in models.items():
        label = f"{name} (chosen)" if name == final else name
        ax.plot(x, annual_churn(average_survival(model, design, months), years), color=MODEL_COLORS[name],
                lw=2, label=label)
    km_rates = annual_churn(pd.Series(km.to_numpy(), index=months[: observed_years + 1]), observed_years)
    ax.plot(np.arange(1, observed_years + 1), km_rates, color=INK, lw=2, marker="o", ms=8, mec="white", mew=2,
            label="Kaplan-Meier (observed)")
    ax.set(xlim=(0.5, years + 0.5), ylim=(0, 0.14), xticks=x, xlabel="Year of tenure",
           ylabel="Churn rate during the year")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_title("Implied churn rate by year of tenure (population average)")
    ax.legend(loc="lower left", ncol=2)
    _save(fig, path)
    return fig


FEATURE_LABELS = {
    "age": "Age, +10 years",
    "address": "Years at current address, +10",
    "marital_Married": "Married (vs. unmarried)",
    "voice_Yes": "Has voice service",
    "internet_Yes": "Has internet service",
    "custcat_E-service": "E-service (vs. Basic)",
    "custcat_Plus service": "Plus service (vs. Basic)",
    "custcat_Total service": "Total service (vs. Basic)",
}


def plot_time_ratios(model, per_ten_years=("age", "address"), path=None):
    """Forest plot of the time ratios of a model (age and address per 10 years, so their size is visible)."""
    table = time_ratios(model)
    scale = pd.Series({c: 10.0 if c in per_ten_years else 1.0 for c in table.index})
    ratio = np.exp(table["coef"] * scale)
    lower = np.exp(np.log(table["lower 95%"]) * scale)
    upper = np.exp(np.log(table["upper 95%"]) * scale)
    order = ratio.sort_values().index
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.axvline(1, color=INK_2, lw=1.5, ls=DASH, zorder=1)
    ax.text(1, len(order) - 0.35, " 1 = no effect", color=INK_2, fontsize=9, va="bottom", ha="left")
    ax.hlines(y, lower[order], upper[order], color=PALETTE[0], lw=2, zorder=2)
    ax.plot(ratio[order], y, "o", color=PALETTE[0], ms=8, mec="white", mew=2, zorder=3)
    for yi, c in zip(y, order):  # label on the side away from the no-effect line
        if ratio[c] < 1:
            ax.text(lower[c] / 1.04, yi, f"×{ratio[c]:.2f}", va="center", ha="right", fontsize=9, color=INK)
        else:
            ax.text(upper[c] * 1.04, yi, f"×{ratio[c]:.2f}", va="center", ha="left", fontsize=9, color=INK)
    ax.set_xscale("log")
    ticks = [0.25, 0.5, 1, 2, 4]
    ax.set(xticks=ticks, xticklabels=[f"×{t:g}" for t in ticks], xlim=(0.2, 6), ylim=(-0.6, len(order) - 0.1),
           yticks=y, yticklabels=[FEATURE_LABELS.get(c, c) for c in order],
           xlabel="Time ratio: multiplies the expected lifetime (log scale, 95% CI)")
    ax.minorticks_off()
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelcolor=INK, length=0)
    ax.set_title("Final LogNormal AFT model: what shortens and what extends a subscriber's life")
    _save(fig, path)
    return fig


def plot_clv_distribution(values: pd.Series, path=None):
    """Histogram of CLV per customer with the mean marked."""
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.hist(values, bins=np.arange(0, values.max() + 50, 50), color=PALETTE[0], edgecolor="white", linewidth=1.5)
    mean = values.mean()
    ax.axvline(mean, color=INK_2, lw=1.5, ls=DASH)
    ax.text(mean, 1.0, f"mean ${mean:,.0f} ", transform=ax.get_xaxis_transform(), ha="right", va="top",
            fontsize=9, color=INK_2)
    ax.xaxis.set_major_formatter(DOLLARS)
    ax.set(xlabel="CLV per customer (72-month horizon)", ylabel="Subscribers")
    ax.grid(axis="x", visible=False)
    ax.set_title("CLV per customer from the final model")
    _save(fig, path)
    return fig


def plot_segments(df: pd.DataFrame, segments: dict[str, str], value: str = "CLV", ncols: int = 3, path=None):
    """Small multiples: mean `value` per level of each segment variable, with the overall mean dashed."""
    nrows = int(np.ceil(len(segments) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 2.9 * nrows), squeeze=False)
    overall = df[value].mean()
    tables = {col: df.groupby(col, observed=True)[value].agg(["mean", "size"]) for col in segments.values()}
    xmax = max(t["mean"].max() for t in tables.values()) * 1.22
    most_levels = max(len(t) for t in tables.values())
    for ax, (title, col) in zip(axes.flat, segments.items()):
        table = tables[col]
        y = np.arange(len(table))[::-1]
        # Same bar thickness in every panel, whatever its number of levels.
        ax.barh(y, table["mean"], height=0.4 * len(table) / most_levels, color=PALETTE[0], zorder=2)
        ax.axvline(overall, color=INK_2, lw=1.5, ls=DASH, zorder=3)
        for yi, v in zip(y, table["mean"]):  # the white box keeps the dashed line from crossing the number
            ax.text(v + xmax * 0.015, yi, f"${v:,.0f}", va="center", fontsize=9, color=INK, zorder=4,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0})
        ax.set(xlim=(0, xmax), ylim=(-0.6, len(table) - 0.4), yticks=y,
               yticklabels=[f"{level}  (n={n})" for level, n in zip(table.index, table["size"])])
        ax.xaxis.set_major_formatter(DOLLARS)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelcolor=INK, length=0)
        ax.set_title(title, fontsize=11)
    for ax in axes.flat[len(segments):]:
        ax.set_visible(False)
    fig.suptitle(f"Mean CLV by segment (dashed line: all subscribers, ${overall:,.0f})", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_value_at_risk(expected_loss: pd.Series, mark: float = 0.2, path=None):
    """Cumulative share of the expected CLV loss captured by targeting subscribers in order of expected loss."""
    ranked = expected_loss.sort_values(ascending=False).to_numpy()
    share_subscribers = np.r_[0, np.arange(1, len(ranked) + 1) / len(ranked)]
    share_loss = np.r_[0, ranked.cumsum() / ranked.sum()]
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.plot([0, 1], [0, 1], color=INK_2, lw=1.5, ls=DASH, label="Random targeting")
    ax.plot(share_subscribers, share_loss, color=PALETTE[0], lw=2, label="Highest expected loss first")
    k = int(round(mark * len(ranked)))
    ax.plot(share_subscribers[k], share_loss[k], "o", color=PALETTE[0], ms=8, mec="white", mew=2)
    ax.annotate(f"Top {mark:.0%} ({k} subscribers)\nhold {share_loss[k]:.0%} of the expected loss",
                (share_subscribers[k], share_loss[k]), xytext=(18, -32), textcoords="offset points", fontsize=9,
                color=INK, arrowprops={"arrowstyle": "-", "color": INK_2, "lw": 1})
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Share of active subscribers targeted",
           ylabel="Share of expected CLV loss covered")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_title("Where the next year's churn loss sits")
    ax.legend(loc="lower right")
    _save(fig, path)
    return fig
