"""
Publication-quality visualizations for EDA, regularized model comparison, and diagnostics.

Generates 10 figures inside figures/: raw vs. log1p target transformation, predictor
collinearity/skewness, high-leverage GrLivArea outliers, stratified split checks, 5-fold
CV vs. holdout benchmarks, ensemble residual diversity & blend weights, regularization paths/
sparsity/coefficients, holdout residual diagnostics, and price-tier/outlier sensitivity.
"""

from pathlib import Path
from typing import Any, Dict

import matplotlib
if matplotlib.get_backend().lower().startswith("tk"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.config import (
    FIGURES_DIR,
    IMPORTANT_NUMERIC_FEATURES,
    IMPORTANT_ORDINAL_FEATURES,
    TARGET,
)

sns.set_theme(style="whitegrid", context="notebook")


def plot_raw_vs_log_target(
    prices: np.ndarray,
    save_path: Path = FIGURES_DIR / "00_saleprice_skew_transform.png",
) -> Path:
    """
    Compare raw SalePrice vs. log1p(SalePrice) distributions, quantiles, and Normal Q-Q plots.

    Highlights right skewness (+1.7435), the mean-median gap, and how log1p normalization
    achieves near-Gaussian symmetry (-0.0148) for regularized linear models and RMSLE.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    raw = np.asarray(prices, dtype=float)
    raw = raw[np.isfinite(raw)]
    raw_k = raw / 1000.0
    log_vals = np.log1p(raw)

    raw_skew = float(stats.skew(raw, bias=False))
    log_skew = float(stats.skew(log_vals, bias=False))
    q25_k, q50_k, q75_k = np.percentile(raw_k, [25, 50, 75])
    mean_k = float(np.mean(raw_k))

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))

    # Top-left: raw SalePrice ($k) with shaded IQR and mean/median markers
    ax_raw = axes[0, 0]
    sns.histplot(raw_k, bins=40, kde=True, stat="density", color="#3b7ddd", alpha=0.55, ax=ax_raw)
    ax_raw.axvspan(q25_k, q75_k, color="#3b7ddd", alpha=0.14, label=f"IQR ({q25_k:.1f}k-{q75_k:.1f}k USD)")
    ax_raw.axvline(mean_k, color="#d62728", linestyle="--", linewidth=1.8, label=f"Mean ({mean_k:.1f}k USD)")
    ax_raw.axvline(q50_k, color="#2ca02c", linestyle="-.", linewidth=1.8, label=f"Median ({q50_k:.1f}k USD)")
    ax_raw.set_title(f"Raw SalePrice Distribution (Skewness = {raw_skew:+.4f})")
    ax_raw.set_xlabel("SalePrice ($ Thousands USD)")
    ax_raw.set_ylabel("Density")
    ax_raw.legend(fontsize=8.5)

    # Top-right: log1p(SalePrice) vs fitted theoretical Normal PDF
    ax_log = axes[0, 1]
    sns.histplot(log_vals, bins=40, kde=True, stat="density", color="#2ca02c", alpha=0.5, ax=ax_log)
    mu_log, sd_log = float(np.mean(log_vals)), float(np.std(log_vals))
    med_log = float(np.median(log_vals))
    grid = np.linspace(log_vals.min(), log_vals.max(), 250)
    ax_log.plot(grid, stats.norm.pdf(grid, mu_log, sd_log), "k--", linewidth=1.6, label="Normal PDF Fit")
    ax_log.axvline(mu_log, color="#d62728", linestyle="--", linewidth=1.5, label=f"Mean ({mu_log:.3f})")
    ax_log.axvline(med_log, color="#1f77b4", linestyle="-.", linewidth=1.5, label=f"Median ({med_log:.3f})")
    ax_log.set_title(f"log1p(SalePrice) Distribution (Skewness = {log_skew:+.4f})")
    ax_log.set_xlabel("log1p(SalePrice)")
    ax_log.set_ylabel("Density")
    ax_log.legend(fontsize=8.5)

    # Bottom-left & bottom-right: Normal Q-Q diagnostics
    ax_qq_raw = axes[1, 0]
    stats.probplot(raw_k, dist="norm", plot=ax_qq_raw)
    ax_qq_raw.get_lines()[0].set_color("#3b7ddd")
    ax_qq_raw.get_lines()[0].set_alpha(0.55)
    ax_qq_raw.get_lines()[0].set_markersize(3.5)
    ax_qq_raw.get_lines()[1].set_color("#d62728")
    ax_qq_raw.set_title("Normal Q-Q Plot: Raw SalePrice ($k)")
    ax_qq_raw.set_ylabel("Ordered SalePrice ($k)")

    ax_qq_log = axes[1, 1]
    stats.probplot(log_vals, dist="norm", plot=ax_qq_log)
    ax_qq_log.get_lines()[0].set_color("#2ca02c")
    ax_qq_log.get_lines()[0].set_alpha(0.55)
    ax_qq_log.get_lines()[0].set_markersize(3.5)
    ax_qq_log.get_lines()[1].set_color("#d62728")
    ax_qq_log.set_title("Normal Q-Q Plot: log1p(SalePrice)")
    ax_qq_log.set_ylabel("Ordered log1p(SalePrice)")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_collinearity_and_skewness(
    df: pd.DataFrame,
    save_path: Path = FIGURES_DIR / "00b_collinearity_and_skewness.png",
) -> Path:
    """
    Visualize multicollinearity among top numeric predictors alongside raw feature skewness.

    Plots a lower-triangular correlation heatmap (including log1p(SalePrice)) paired with a
    skewness bar chart highlighting features exceeding SkewLogTransformer's +/-0.75 threshold.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    top_cols = [
        c
        for c in (
            "OverallQual",
            "GrLivArea",
            "GarageCars",
            "GarageArea",
            "TotalBsmtSF",
            "YearBuilt",
            "1stFlrSF",
            "YearRemodAdd",
            "GarageYrBlt",
            "FullBath",
        )
        if c in df.columns
    ]

    work = df[top_cols].copy()
    work.insert(0, "log1p(SalePrice)", np.log1p(df[TARGET].to_numpy()))
    corr_mat = work.corr()
    mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)

    skew_rows = []
    for col in top_cols:
        vals = df[col].dropna().to_numpy(dtype=float)
        skew_rows.append({"feature": col, "skew": float(stats.skew(vals, bias=False))})
    skew_df = pd.DataFrame(skew_rows).sort_values("skew", ascending=True).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Left panel: collinearity heatmap across log1p(SalePrice) and top 10 numeric predictors
    ax_hm = axes[0]
    sns.heatmap(
        corr_mat,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        annot_kws={"size": 8.5},
        ax=ax_hm,
    )
    ax_hm.set_title("Correlation Matrix: log1p(SalePrice) & Top 10 Predictors")
    ax_hm.tick_params(axis="x", rotation=40)
    ax_hm.tick_params(axis="y", rotation=0)

    # Right panel: raw skewness vs +/-0.75 SkewLogTransformer threshold
    ax_sk = axes[1]
    colors = ["#e67e22" if abs(v) > 0.75 else "#3b7ddd" for v in skew_df["skew"]]
    bars = ax_sk.barh(skew_df["feature"], skew_df["skew"], color=colors, alpha=0.9)
    ax_sk.axvline(0.75, color="#d62728", linestyle="--", linewidth=1.4, label="|skew| = 0.75 threshold")
    ax_sk.axvline(-0.75, color="#d62728", linestyle="--", linewidth=1.4)
    ax_sk.axvline(0.0, color="black", linewidth=0.8)

    for b, val in zip(bars, skew_df["skew"]):
        offset = 0.04 if val >= 0 else -0.04
        ha = "left" if val >= 0 else "right"
        ax_sk.text(
            val + offset,
            b.get_y() + b.get_height() / 2,
            f"{val:+.2f}",
            va="center",
            ha=ha,
            fontsize=8.5,
        )

    ax_sk.set_xlim(-1.05, 1.85)
    ax_sk.set_title("Raw Skewness vs. SkewLogTransformer (+/-0.75) Threshold")
    ax_sk.set_xlabel("Sample Skewness")
    ax_sk.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_high_leverage_outliers(
    df: pd.DataFrame,
    save_path: Path = FIGURES_DIR / "00c_high_leverage_outliers.png",
) -> Path:
    """
    Demonstrate high-leverage GrLivArea > 4,000 sq ft properties in raw and log1p price space.

    Overlays linear OLS trendlines fitted with and without the three Partial-sale outliers
    to show leverage pull and how log1p scaling stabilizes luxury-tier fit.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    x = df["GrLivArea"].to_numpy(dtype=float)
    y_raw_k = df[TARGET].to_numpy(dtype=float) / 1000.0
    y_log = np.log1p(df[TARGET].to_numpy(dtype=float))

    regular_mask = x <= 4000
    luxury_mask = (x > 4000) & (df[TARGET].to_numpy() >= 500000)
    partial_mask = (x > 4000) & (df[TARGET].to_numpy() < 300000)
    clean_mask = ~partial_mask

    x_grid = np.linspace(x.min(), x.max(), 200)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))
    panels = [
        (axes[0], y_raw_k, "SalePrice ($ Thousands USD)", "Raw Scale: GrLivArea vs. SalePrice"),
        (axes[1], y_log, "log1p(SalePrice)", "Log Scale: GrLivArea vs. log1p(SalePrice)"),
    ]

    for idx, (ax, y_vals, ylabel, title) in enumerate(panels):
        ax.scatter(x[regular_mask], y_vals[regular_mask], alpha=0.32, s=18, color="#3b7ddd", label="Regular Homes (<= 4,000 sq ft)")
        ax.scatter(x[luxury_mask], y_vals[luxury_mask], s=75, marker="D", color="#2ca02c", edgecolor="black", linewidth=0.7, zorder=4, label="Luxury Mansions (> 4,000 sq ft)")
        ax.scatter(x[partial_mask], y_vals[partial_mask], s=90, marker="X", color="#d62728", edgecolor="black", linewidth=0.6, zorder=5, label="Partial-Sale Outliers (n=3)")

        slope_all, inter_all = np.polyfit(x, y_vals, 1)
        slope_clean, inter_clean = np.polyfit(x[clean_mask], y_vals[clean_mask], 1)
        ax.plot(x_grid, slope_all * x_grid + inter_all, color="#d62728", linestyle="--", linewidth=1.8, label="OLS Fit (All Homes)")
        ax.plot(x_grid, slope_clean * x_grid + inter_clean, color="#1f77b4", linestyle="-", linewidth=1.8, label="OLS Fit (Excl. 3 Outliers)")

        ax.axvline(4000, color="gray", linestyle=":", linewidth=1.3)
        ax.text(4040, y_vals.min() + 0.04 * (y_vals.max() - y_vals.min()), "4,000 sq ft", fontsize=8.5, color="#555555")

        # Annotate luxury cluster and Partial-sale outlier cluster cleanly
        lux_x = float(x[luxury_mask].mean())
        lux_y = float(y_vals[luxury_mask].mean())
        ax.annotate(
            "2 luxury sales\n(745k-755k USD)" if idx == 0 else "2 luxury sales\n(on log trend)",
            xy=(lux_x, lux_y),
            xytext=(lux_x - 1450, lux_y - 85) if idx == 0 else (lux_x - 1150, lux_y + 0.52),
            fontsize=8.5,
            arrowprops={"arrowstyle": "->", "color": "#2ca02c", "lw": 1.1},
        )

        part_x = float(x[partial_mask].mean())
        part_y = float(y_vals[partial_mask].mean())
        ax.annotate(
            "3 Partial-sale outliers\n(160k-185k USD)",
            xy=(part_x, part_y),
            xytext=(part_x - 1550, part_y - (110 if idx == 0 else 0.85)),
            fontsize=8.5,
            color="#a61c1c",
            arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.1},
        )

        ax.set_title(title)
        ax.set_xlabel("GrLivArea (sq ft)")
        ax.set_ylabel(ylabel)
        ax.legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_target_distribution(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    save_path: Path = FIGURES_DIR / "01_target_distribution.png",
) -> Path:
    """Plot log1p(SalePrice) density comparison between Train (80%) and Holdout Test (20%)."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.2, 4.5))

    sns.kdeplot(np.log1p(train_df[TARGET]), fill=True, alpha=0.4, label=f"Train (n={len(train_df)})", ax=ax)
    sns.kdeplot(np.log1p(test_df[TARGET]), fill=True, alpha=0.4, label=f"Holdout Test (n={len(test_df)})", ax=ax)

    ax.set_title("Stratified Split Target Check: log1p(SalePrice) Train vs. Holdout Test")
    ax.set_xlabel("log1p(SalePrice)")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_feature_distributions(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    save_path: Path = FIGURES_DIR / "02_feature_distributions.png",
) -> Path:
    """
    Plot Train vs. Holdout Test feature distributions with discrete ordinals and normalized shares.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(16, 13))
    gs = fig.add_gridspec(3, 3, hspace=0.42, wspace=0.28)

    combined = pd.concat(
        [
            train_df.assign(Split="Train (80%)"),
            test_df.assign(Split="Holdout Test (20%)"),
        ],
        ignore_index=True,
    )

    # Top 6 panels: continuous numeric KDEs with dynamic per-feature titles
    for idx, feat in enumerate(IMPORTANT_NUMERIC_FEATURES):
        ax = fig.add_subplot(gs[idx // 3, idx % 3])
        if feat in combined.columns:
            for split_name in ("Train (80%)", "Holdout Test (20%)"):
                vals = combined.loc[combined["Split"] == split_name, feat].dropna()
                sns.kdeplot(vals, fill=True, alpha=0.30, label=split_name, ax=ax)
        ax.set_title(f"Distribution of {feat} (Train vs. Test)")
        ax.set_xlabel(feat)
        ax.set_ylabel("Density")
        if idx == 0:
            ax.legend(fontsize=8)

    # Bottom-left & bottom-middle: discrete relative-proportion bar charts for ordinal features
    for j, feat in enumerate(IMPORTANT_ORDINAL_FEATURES):
        ax = fig.add_subplot(gs[2, j])
        if feat in combined.columns:
            prop_df = (
                combined.groupby(["Split", feat], observed=True)
                .size()
                .groupby(level=0)
                .apply(lambda s: s / s.sum())
                .reset_index(level=0, drop=True)
                .rename("Proportion")
                .reset_index()
            )
            sns.barplot(data=prop_df, x=feat, y="Proportion", hue="Split", ax=ax)
            ax.legend_.remove()
        ax.set_title(f"Discrete Proportions of {feat}")
        ax.set_xlabel(feat)
        ax.set_ylabel("Proportion")

    # Bottom-right: proportion-normalized Neighborhood comparison across Train vs. Holdout Test
    ax_nb = fig.add_subplot(gs[2, 2])
    if "Neighborhood" in combined.columns:
        nb_prop = (
            combined.groupby(["Split", "Neighborhood"], observed=True)
            .size()
            .groupby(level=0)
            .apply(lambda s: s / s.sum())
            .reset_index(level=0, drop=True)
            .rename("Proportion")
            .reset_index()
        )
        top_nbs = (
            nb_prop.groupby("Neighborhood")["Proportion"]
            .mean()
            .sort_values(ascending=False)
            .head(12)
            .index
        )
        sns.barplot(
            data=nb_prop[nb_prop["Neighborhood"].isin(top_nbs)],
            x="Neighborhood",
            y="Proportion",
            hue="Split",
            ax=ax_nb,
        )
        ax_nb.tick_params(axis="x", rotation=45)
        ax_nb.legend(fontsize=8)
    ax_nb.set_title("Top 12 Neighborhoods (Normalized Proportions)")
    ax_nb.set_xlabel("Neighborhood")
    ax_nb.set_ylabel("Proportion")

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_model_cv_comparison(
    metrics_df: pd.DataFrame,
    save_path: Path = FIGURES_DIR / "03_model_cv_comparison.png",
) -> Path:
    """Plot 5-fold OOF RMSLE (with fold std bars) and holdout test RMSLE across models."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df = metrics_df.sort_values("oof_rmsle", ascending=True).reset_index(drop=True)

    has_test = "test_rmsle" in df.columns
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(df))
    width = 0.36 if has_test else 0.55

    bars_oof = ax.bar(
        x - (width / 2 if has_test else 0),
        df["oof_rmsle"],
        width=width,
        yerr=df["oof_fold_std"],
        capsize=4,
        label="5-Fold OOF RMSLE",
        color="#3b7ddd",
        alpha=0.9,
    )
    if has_test:
        bars_test = ax.bar(
            x + width / 2,
            df["test_rmsle"],
            width=width,
            label="Holdout Test RMSLE",
            color="#2ca02c",
            alpha=0.85,
        )
        for b in bars_test:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.0015,
                f"{b.get_height():.4f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    for b, std in zip(bars_oof, df["oof_fold_std"]):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + std + 0.002,
            f"{b.get_height():.4f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    max_top = float(max((df["oof_rmsle"] + df["oof_fold_std"]).max(), df["test_rmsle"].max() if has_test else 0.0))
    ax.set_xticks(x)
    ax.set_xticklabels(df["model"], rotation=15)
    ax.set_ylabel("RMSLE (log1p SalePrice)")
    ax.set_title("Model Benchmark: Ridge, Lasso, Elastic Net, GBDT & Ensembles")
    ax.set_ylim(0, max_top * 1.28)
    ax.legend(loc="upper center", ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_ensemble_diversity_and_weights(
    bench_res: Dict[str, Any],
    save_path: Path = FIGURES_DIR / "03b_ensemble_diversity_and_weights.png",
) -> Path:
    """
    Visualize out-of-fold residual correlations alongside optimal SLSQP blend weights.

    Shows why linear models share highly correlated errors while GBDT supplies
    complementary error diversity that lowers ensemble RMSLE.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    base_models = list(bench_res["blend_weights"].keys())
    y_log = bench_res["y_train_log"]

    resid_df = pd.DataFrame({
        m: y_log - bench_res["oof_preds"][m]
        for m in base_models
    })
    corr_mat = resid_df.corr()

    weights_pct = pd.Series({m: 100.0 * w for m, w in bench_res["blend_weights"].items()}).sort_values(ascending=True)
    linear_share = sum(w for m, w in weights_pct.items() if m != "GBDT")
    gbdt_share = float(weights_pct.get("GBDT", 0.0))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # Left panel: OOF residual correlation heatmap across base models
    ax_hm = axes[0]
    sns.heatmap(
        corr_mat,
        annot=True,
        fmt=".3f",
        cmap="YlOrRd",
        vmin=0.5,
        vmax=1.0,
        linewidths=0.6,
        cbar_kws={"shrink": 0.82},
        annot_kws={"size": 10},
        ax=ax_hm,
    )
    ax_hm.set_title("Out-of-Fold Residual Correlation Across Base Models")
    ax_hm.tick_params(axis="x", rotation=15)
    ax_hm.tick_params(axis="y", rotation=0)

    # Right panel: optimal non-negative simplex blend weights (%)
    ax_w = axes[1]
    colors = ["#2ca02c" if m == "GBDT" else "#3b7ddd" for m in weights_pct.index]
    bars = ax_w.barh(weights_pct.index, weights_pct.values, color=colors, alpha=0.9)
    for b in bars:
        ax_w.text(
            b.get_width() + 1.2,
            b.get_y() + b.get_height() / 2,
            f"{b.get_width():.1f}%",
            va="center",
            ha="left",
            fontsize=9.5,
        )

    ax_w.set_xlim(0, max(weights_pct.max() * 1.24, 70))
    ax_w.set_xlabel("Simplex Blend Weight (%)")
    ax_w.set_title(
        f"Optimal SLSQP Blend Weights (Linear: {linear_share:.1f}% | GBDT: {gbdt_share:.1f}%)"
    )

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_regularization_analysis(
    reg_diag: Dict[str, Any],
    save_path: Path = FIGURES_DIR / "04_regularization_analysis.png",
) -> Path:
    """
    Create 3-panel regularization figure: CV alpha paths, feature sparsity, and top coefficients.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # Panel A: Regularization paths (CV RMSLE vs log10(alpha))
    ax_path = axes[0]
    for name, path_data in reg_diag["alpha_paths"].items():
        alphas = np.array(path_data["alphas"])
        rmses = np.array(path_data["cv_rmsle"])
        order = np.argsort(alphas)
        ax_path.plot(np.log10(alphas[order]), rmses[order], label=name, linewidth=2)
        best_a = reg_diag["summary"][name]["alpha"]
        ax_path.axvline(np.log10(best_a), linestyle="--", alpha=0.5)
    ax_path.set_title("Regularization Path: CV RMSLE vs log10(alpha)")
    ax_path.set_xlabel("log10(alpha)")
    ax_path.set_ylabel("CV RMSLE")
    ax_path.legend()

    # Panel B: Feature sparsity comparison (retained vs total encoded features)
    ax_sp = axes[1]
    sp_rows = [
        {
            "model": name,
            "nonzero": info["nonzero_features"],
            "total": info["total_features"],
        }
        for name, info in reg_diag["summary"].items()
    ]
    sp_df = pd.DataFrame(sp_rows)
    bars = ax_sp.bar(sp_df["model"], sp_df["nonzero"], color=["#3b7ddd", "#e67e22", "#8e44ad"])
    for b, tot in zip(bars, sp_df["total"]):
        ax_sp.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 3,
            f"{int(b.get_height())}/{tot}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax_sp.set_title("Feature Selection Sparsity (Non-Zero Coefficients)")
    ax_sp.set_ylabel("Active Features")
    ax_sp.set_ylim(0, sp_df["total"].max() * 1.15)

    # Panel C: Top 15 Elastic Net feature coefficients (signed magnitude)
    ax_coef = axes[2]
    top_df = reg_diag["top_coefficients_df"].head(15).iloc[::-1]
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in top_df["feature"]]
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in top_df["coef"]]
    ax_coef.barh(clean_names, top_df["coef"], color=colors)
    ax_coef.axvline(0, color="black", linewidth=0.8)
    ax_coef.set_title("Top 15 Elastic Net Coefficients (log1p Scale)")
    ax_coef.set_xlabel("Coefficient Weight")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_holdout_diagnostics(
    diag_res: Dict[str, Any],
    test_df: pd.DataFrame,
    save_path: Path = FIGURES_DIR / "05_holdout_diagnostics.png",
) -> Path:
    """
    Plot holdout Predicted vs. Actual, Residuals vs. Fitted, and Residuals vs. GrLivArea.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    y_true = diag_res["y_test_log"]
    y_pred = diag_res["y_pred_log"]
    residuals = diag_res["log_residuals"]
    stats_info = diag_res["residual_stats"]
    overall = diag_res["overall_holdout_metrics"]
    best_name = diag_res["best_model_name"]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # Panel A: Predicted vs Actual log1p(SalePrice)
    ax_sc = axes[0]
    ax_sc.scatter(y_pred, y_true, alpha=0.45, s=18, color="#2ca02c")
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax_sc.plot(lims, lims, "k--", linewidth=1.3, label="Identity (y = x)")
    ax_sc.set_title(
        f"{best_name} Holdout: RMSLE={overall['rmsle']:.4f}, R2={overall['r2_log']:.4f}"
    )
    ax_sc.set_xlabel("Predicted log1p(SalePrice)")
    ax_sc.set_ylabel("Actual log1p(SalePrice)")
    ax_sc.legend(fontsize=8.5)

    # Panel B: Residuals vs Fitted (homoscedasticity check)
    ax_fit = axes[1]
    large_mask = np.abs(residuals) > 0.30
    ax_fit.scatter(y_pred[~large_mask], residuals[~large_mask], alpha=0.45, s=16, color="#3b7ddd", label="|resid| <= 0.30")
    if large_mask.any():
        ax_fit.scatter(y_pred[large_mask], residuals[large_mask], alpha=0.85, s=36, marker="X", color="#d62728", label="|resid| > 0.30")
    ax_fit.axhline(0, color="red", linestyle="--", linewidth=1.2)
    ax_fit.set_title(f"Residuals vs. Fitted (r = {stats_info['pearson_vs_fitted']:.3f})")
    ax_fit.set_xlabel("Predicted log1p(SalePrice)")
    ax_fit.set_ylabel("Residual: Actual - Predicted (log1p)")
    ax_fit.legend(fontsize=8.5)

    # Panel C: Residuals vs GrLivArea
    ax_gr = axes[2]
    gr_vals = test_df["GrLivArea"].to_numpy(dtype=float)
    ax_gr.scatter(gr_vals[~large_mask], residuals[~large_mask], alpha=0.45, s=16, color="#8e44ad", label="|resid| <= 0.30")
    if large_mask.any():
        ax_gr.scatter(gr_vals[large_mask], residuals[large_mask], alpha=0.85, s=36, marker="X", color="#d62728", label="|resid| > 0.30")
    ax_gr.axhline(0, color="red", linestyle="--", linewidth=1.2)
    ax_gr.axvline(4000, color="gray", linestyle=":", linewidth=1.2, label="4,000 sq ft")
    ax_gr.set_title(f"Residuals vs. GrLivArea (r = {stats_info['pearson_vs_grlivarea']:.3f})")
    ax_gr.set_xlabel("GrLivArea (sq ft)")
    ax_gr.set_ylabel("Residual: Actual - Predicted (log1p)")
    ax_gr.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_tier_and_outlier_sensitivity(
    diag_res: Dict[str, Any],
    save_path: Path = FIGURES_DIR / "06_tier_and_outlier_sensitivity.png",
) -> Path:
    """
    Plot holdout errors across SalePrice quartiles and sensitivity to training-only outlier removal.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    tier_df = diag_res["tier_breakdown_df"]
    sens_df = diag_res["outlier_sensitivity"]["comparison_df"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))

    # Panel A: Quartile RMSLE bars + MdAPE (%) secondary line
    ax_q = axes[0]
    x_q = np.arange(len(tier_df))
    bars_q = ax_q.bar(x_q, tier_df["rmsle"], width=0.52, color="#3b7ddd", alpha=0.88, label="Holdout RMSLE")
    for b in bars_q:
        ax_q.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.0025,
            f"{b.get_height():.4f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax_q.set_xticks(x_q)
    ax_q.set_xticklabels(tier_df["price_tier"], rotation=12)
    ax_q.set_ylabel("RMSLE (log1p SalePrice)", color="#1f4e99")
    ax_q.set_ylim(0, tier_df["rmsle"].max() * 1.25)

    ax_q2 = ax_q.twinx()
    ax_q2.plot(x_q, tier_df["mdape_pct"], color="#e67e22", marker="o", linewidth=2, label="MdAPE (%)")
    ax_q2.set_ylabel("Median Absolute % Error (MdAPE)", color="#b35900")
    ax_q2.set_ylim(0, tier_df["mdape_pct"].max() * 1.30)
    ax_q2.grid(False)

    h1, l1 = ax_q.get_legend_handles_labels()
    h2, l2 = ax_q2.get_legend_handles_labels()
    ax_q.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.5)
    ax_q.set_title("Holdout Error Across SalePrice Quartiles")

    # Panel B: Holdout Test RMSLE with vs. without training-fold Partial-sale outliers
    ax_s = axes[1]
    x_s = np.arange(len(sens_df))
    width = 0.36
    b_with = ax_s.bar(
        x_s - width / 2,
        sens_df["test_rmsle_with_outliers"],
        width=width,
        color="#7f8c8d",
        alpha=0.9,
        label="Trained on All Rows",
    )
    b_excl = ax_s.bar(
        x_s + width / 2,
        sens_df["test_rmsle_excl_train_outliers"],
        width=width,
        color="#2ca02c",
        alpha=0.88,
        label="Excl. Training-Fold Outliers",
    )
    for b in list(b_with) + list(b_excl):
        ax_s.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.0015,
            f"{b.get_height():.4f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    ax_s.set_xticks(x_s)
    ax_s.set_xticklabels(sens_df["model"], rotation=15)
    ax_s.set_ylabel("Untouched Holdout Test RMSLE")
    ax_s.set_ylim(0, max(sens_df["test_rmsle_with_outliers"].max(), sens_df["test_rmsle_excl_train_outliers"].max()) * 1.18)
    ax_s.set_title("Outlier Sensitivity: Excluding Partial-Sale Outliers in Train Only")
    ax_s.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path
