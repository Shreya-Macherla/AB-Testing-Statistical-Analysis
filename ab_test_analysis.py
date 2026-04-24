"""
A/B Test Analysis Pipeline
Dataset: E-commerce A/B test — control vs treatment conversion rates.
Covers: power analysis, frequentist testing, Bayesian analysis, and
a stakeholder-ready summary of results.

Dataset: https://www.kaggle.com/datasets/zhangluyuan/ab-testing
(or use the synthetic generator below if Kaggle is unavailable)
"""

from __future__ import annotations
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from scipy.stats import beta as beta_dist
import warnings
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# 1. POWER ANALYSIS — determine required sample size before running the test
# ---------------------------------------------------------------------------

def required_sample_size(
    baseline_rate: float,
    minimum_detectable_effect: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """
    Calculates minimum sample size per group using the standard formula
    for comparing two proportions.
    """
    p1 = baseline_rate
    p2 = baseline_rate * (1 + minimum_detectable_effect)
    p_pooled = (p1 + p2) / 2

    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)

    n = (
        (z_alpha * np.sqrt(2 * p_pooled * (1 - p_pooled))
         + z_beta * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
        / (p2 - p1) ** 2
    )
    return int(np.ceil(n))


# ---------------------------------------------------------------------------
# 2. LOAD OR GENERATE DATA
# ---------------------------------------------------------------------------

def load_or_generate_data(filepath: Optional[str] = None) -> pd.DataFrame:
    """
    Loads a Kaggle A/B test CSV or generates synthetic data with
    realistic conversion rates (control ~12%, treatment ~14%).
    """
    if filepath:
        df = pd.read_csv(filepath)
        df.columns = [c.lower().replace(" ", "_") for c in df.columns]
        return df

    rng = np.random.default_rng(42)
    n = 10_000  # 5K per group

    control_converted = rng.binomial(1, 0.1201, n // 2)
    treatment_converted = rng.binomial(1, 0.1274, n // 2)

    df = pd.DataFrame({
        "user_id": range(1, n + 1),
        "group": ["control"] * (n // 2) + ["treatment"] * (n // 2),
        "converted": np.concatenate([control_converted, treatment_converted]),
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="10min"),
    })
    print("[DATA]  Generated synthetic A/B test data (n=10,000 users)")
    return df


# ---------------------------------------------------------------------------
# 3. DESCRIPTIVE STATISTICS
# ---------------------------------------------------------------------------

def describe_experiment(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("group")["converted"]
        .agg(
            users="count",
            conversions="sum",
            conversion_rate=lambda x: round(x.mean() * 100, 3),
        )
        .reset_index()
    )
    summary["lift_vs_control"] = (
        summary["conversion_rate"] / summary.loc[summary["group"] == "control", "conversion_rate"].values[0] - 1
    ).round(4)
    return summary


# ---------------------------------------------------------------------------
# 4. FREQUENTIST TEST — two-proportion z-test
# ---------------------------------------------------------------------------

def frequentist_test(df: pd.DataFrame, alpha: float = 0.05) -> dict:
    control = df[df["group"] == "control"]["converted"]
    treatment = df[df["group"] == "treatment"]["converted"]

    n_c, n_t = len(control), len(treatment)
    conv_c, conv_t = control.sum(), treatment.sum()
    p_c, p_t = conv_c / n_c, conv_t / n_t
    p_pool = (conv_c + conv_t) / (n_c + n_t)

    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n_c + 1 / n_t))
    z_stat = (p_t - p_c) / se
    p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))

    ci_diff = stats.norm.interval(1 - alpha, loc=p_t - p_c, scale=se)

    return {
        "control_rate": round(p_c, 5),
        "treatment_rate": round(p_t, 5),
        "absolute_lift": round(p_t - p_c, 5),
        "relative_lift_pct": round((p_t - p_c) / p_c * 100, 2),
        "z_statistic": round(z_stat, 4),
        "p_value": round(p_value, 6),
        "statistically_significant": p_value < alpha,
        "ci_lower": round(ci_diff[0], 5),
        "ci_upper": round(ci_diff[1], 5),
        "alpha": alpha,
    }


# ---------------------------------------------------------------------------
# 5. BAYESIAN ANALYSIS — Beta-Binomial conjugate model
# ---------------------------------------------------------------------------

def bayesian_analysis(df: pd.DataFrame, n_samples: int = 50_000) -> dict:
    """
    Uses Beta(1,1) uninformative prior and updates with observed conversions.
    Returns P(treatment > control) and expected lift distribution.
    """
    rng = np.random.default_rng(0)

    control = df[df["group"] == "control"]["converted"]
    treatment = df[df["group"] == "treatment"]["converted"]

    # Posterior parameters: Beta(alpha=1+conversions, beta=1+non-conversions)
    alpha_c = 1 + control.sum()
    beta_c = 1 + (len(control) - control.sum())
    alpha_t = 1 + treatment.sum()
    beta_t = 1 + (len(treatment) - treatment.sum())

    samples_c = rng.beta(alpha_c, beta_c, n_samples)
    samples_t = rng.beta(alpha_t, beta_t, n_samples)

    prob_treatment_better = (samples_t > samples_c).mean()
    expected_lift = (samples_t - samples_c).mean()
    lift_95_ci = np.percentile(samples_t - samples_c, [2.5, 97.5])

    return {
        "prob_treatment_better": round(prob_treatment_better, 4),
        "expected_lift": round(expected_lift, 5),
        "lift_95_ci": (round(lift_95_ci[0], 5), round(lift_95_ci[1], 5)),
        "posterior_params": {
            "control": (alpha_c, beta_c),
            "treatment": (alpha_t, beta_t),
        },
        "samples": {"control": samples_c, "treatment": samples_t},
    }


# ---------------------------------------------------------------------------
# 6. VISUALISATIONS
# ---------------------------------------------------------------------------

def plot_results(freq_results: dict, bayes_results: dict, output_path: str = "outputs/ab_test_results.png"):
    import os
    os.makedirs("outputs", exist_ok=True)

    fig = plt.figure(figsize=(16, 10))
    fig.suptitle("A/B Test Analysis Dashboard", fontsize=16, fontweight="bold", y=1.01)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    # ---- 1. Conversion rates bar chart
    ax1 = fig.add_subplot(gs[0, 0])
    groups = ["Control", "Treatment"]
    rates = [freq_results["control_rate"] * 100, freq_results["treatment_rate"] * 100]
    colors = ["#4C72B0", "#DD8452"]
    bars = ax1.bar(groups, rates, color=colors, width=0.5, edgecolor="white")
    ax1.set_ylabel("Conversion Rate (%)")
    ax1.set_title("Conversion Rate by Group")
    for bar, rate in zip(bars, rates):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                 f"{rate:.2f}%", ha="center", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, max(rates) * 1.25)

    # ---- 2. Lift with confidence interval
    ax2 = fig.add_subplot(gs[0, 1])
    lift = freq_results["absolute_lift"] * 100
    ci_low = freq_results["ci_lower"] * 100
    ci_high = freq_results["ci_upper"] * 100
    color = "#2ca02c" if lift > 0 else "#d62728"
    ax2.barh(["Absolute Lift"], [lift], xerr=[[lift - ci_low], [ci_high - lift]],
             color=color, capsize=8, height=0.4)
    ax2.axvline(0, color="black", linestyle="--", linewidth=1)
    ax2.set_xlabel("Conversion Rate Lift (%)")
    ax2.set_title(f"Absolute Lift + 95% CI\np = {freq_results['p_value']:.4f} "
                  f"({'✓ Significant' if freq_results['statistically_significant'] else '✗ Not Significant'})")

    # ---- 3. Bayesian posterior distributions
    ax3 = fig.add_subplot(gs[0, 2])
    samples_c = bayes_results["samples"]["control"]
    samples_t = bayes_results["samples"]["treatment"]
    ax3.hist(samples_c * 100, bins=80, alpha=0.6, color="#4C72B0", label="Control", density=True)
    ax3.hist(samples_t * 100, bins=80, alpha=0.6, color="#DD8452", label="Treatment", density=True)
    ax3.set_xlabel("Conversion Rate (%)")
    ax3.set_ylabel("Density")
    ax3.set_title(f"Posterior Distributions\nP(Treatment > Control) = "
                  f"{bayes_results['prob_treatment_better']:.1%}")
    ax3.legend()

    # ---- 4. Lift distribution (Bayesian)
    ax4 = fig.add_subplot(gs[1, :2])
    lift_samples = (samples_t - samples_c) * 100
    ax4.hist(lift_samples, bins=100, color="#9467bd", alpha=0.7, density=True, edgecolor="none")
    ax4.axvline(0, color="red", linestyle="--", linewidth=1.5, label="No effect")
    ax4.axvline(lift_samples.mean(), color="green", linestyle="-", linewidth=2,
                label=f"Mean lift = {lift_samples.mean():.3f}%")
    ci = bayes_results["lift_95_ci"]
    ax4.axvspan(ci[0] * 100, ci[1] * 100, alpha=0.15, color="green", label="95% credible interval")
    ax4.set_xlabel("Lift in Conversion Rate (%)")
    ax4.set_ylabel("Density")
    ax4.set_title("Bayesian Lift Distribution")
    ax4.legend()

    # ---- 5. Summary KPI table
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.axis("off")
    table_data = [
        ["Metric", "Value"],
        ["Control rate", f"{freq_results['control_rate']*100:.3f}%"],
        ["Treatment rate", f"{freq_results['treatment_rate']*100:.3f}%"],
        ["Relative lift", f"{freq_results['relative_lift_pct']:+.2f}%"],
        ["p-value", f"{freq_results['p_value']:.4f}"],
        ["Significant?", "Yes ✓" if freq_results["statistically_significant"] else "No ✗"],
        ["P(T > C) Bayesian", f"{bayes_results['prob_treatment_better']:.1%}"],
    ]
    table = ax5.table(cellText=table_data[1:], colLabels=table_data[0],
                      cellLoc="center", loc="center", bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.auto_set_column_width([0, 1])
    ax5.set_title("Results Summary", fontweight="bold", pad=12)

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"[PLOT]  Saved to {output_path}")
    plt.close()


# ---------------------------------------------------------------------------
# 7. STAKEHOLDER SUMMARY
# ---------------------------------------------------------------------------

def print_stakeholder_summary(freq: dict, bayes: dict, power_n: int):
    sig = freq["statistically_significant"]
    recommend = "SHIP IT" if sig and freq["relative_lift_pct"] > 0 else "DO NOT SHIP"

    print("\n" + "=" * 65)
    print("  A/B TEST — STAKEHOLDER SUMMARY")
    print("=" * 65)
    print(f"\n  Experiment Design")
    print(f"    Required sample size (per group): {power_n:,}")
    print(f"\n  Results")
    print(f"    Control conversion rate : {freq['control_rate']*100:.3f}%")
    print(f"    Treatment conversion rate: {freq['treatment_rate']*100:.3f}%")
    print(f"    Relative lift           : {freq['relative_lift_pct']:+.2f}%")
    print(f"    95% CI on lift          : [{freq['ci_lower']*100:.3f}%, {freq['ci_upper']*100:.3f}%]")
    print(f"\n  Statistical Significance (Frequentist)")
    print(f"    z-statistic : {freq['z_statistic']:.4f}")
    print(f"    p-value     : {freq['p_value']:.6f}")
    print(f"    Significant at α=0.05: {'Yes' if sig else 'No'}")
    print(f"\n  Bayesian Evidence")
    print(f"    P(Treatment > Control): {bayes['prob_treatment_better']:.1%}")
    print(f"    Expected lift         : {bayes['expected_lift']*100:.4f}%")
    print(f"    95% Credible interval : [{bayes['lift_95_ci'][0]*100:.3f}%, {bayes['lift_95_ci'][1]*100:.3f}%]")
    print(f"\n  Recommendation: {recommend}")
    print("=" * 65 + "\n")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("[POWER] Calculating required sample size...")
    n_required = required_sample_size(
        baseline_rate=0.12,
        minimum_detectable_effect=0.05,
        alpha=0.05,
        power=0.80,
    )
    print(f"[POWER] Required per group: {n_required:,} users\n")

    df = load_or_generate_data()
    print("\n[DESC]  Experiment summary:")
    print(describe_experiment(df).to_string(index=False))

    print("\n[FREQ]  Running frequentist two-proportion z-test...")
    freq = frequentist_test(df)

    print("\n[BAYES] Running Bayesian Beta-Binomial analysis...")
    bayes = bayesian_analysis(df)

    print_stakeholder_summary(freq, bayes, n_required)
    plot_results(freq, bayes)
    print("[DONE]  Run complete. See outputs/ab_test_results.png")
