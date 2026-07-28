"""Clinical visualizations for thyroid dosing analysis."""

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns

from simic_combine.data import load_data, get_treatment_data, get_controlled_cases, get_mixed_model_data, CONTROL_STATUS
from simic_combine.model import fit_allometric_model, AllometricModel, fit_mixed_model, MixedAllometricModel


# Color scheme for control status
CONTROL_COLORS = {
    1: "#2ecc71",  # Green - Controlled
    2: "#3498db",  # Blue - Undertreated
    3: "#e74c3c",  # Red - Overtreated
    4: "#9b59b6",  # Purple - Elevated TT4 and TSH
    5: "#f39c12",  # Orange - Normal TT4, elevated TSH
}

CONTROL_LABELS = {
    1: "Controlled",
    2: "Undertreated",
    3: "Overtreated",
    4: "High TT4 & TSH",
    5: "Normal TT4, High TSH",
}


def setup_style():
    """Configure matplotlib for publication-quality figures."""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def plot_dose_vs_weight(
    df: pd.DataFrame,
    model: AllometricModel,
    ax: Optional[plt.Axes] = None,
    show_ci: bool = True,
) -> plt.Axes:
    """
    Plot total daily dose vs weight with fitted curve.

    Graph 1: Shows dose-weight relationship colored by control status.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 7))

    # Plot scatter points colored by control status
    for control, color in CONTROL_COLORS.items():
        subset = df[df["Control"] == control]
        if len(subset) > 0:
            ax.scatter(
                subset["Weight"],
                subset["daily_dose_mcg"],
                c=color,
                label=CONTROL_LABELS[control],
                alpha=0.7,
                edgecolors="white",
                linewidth=0.5,
                s=60,
            )

    # Plot fitted curve
    w_range = np.linspace(df["Weight"].min() * 0.9, df["Weight"].max() * 1.1, 100)
    pred, lower, upper = model.predict_with_ci(w_range)

    ax.plot(w_range, pred, color="black", linewidth=2, label="Optimal fit")

    if show_ci:
        ax.fill_between(w_range, lower, upper, alpha=0.2, color="black", label="95% CI")

    # Add equation text
    eq_text = f"Dose = {model.a:.1f} × W^{model.b:.2f}\nR² = {model.r_squared:.3f}"
    ax.text(
        0.05, 0.95, eq_text,
        transform=ax.transAxes,
        fontsize=11,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    ax.set_xlabel("Weight (kg)")
    ax.set_ylabel("Total Daily Dose (mcg)")
    ax.set_title("T4 Dose vs Weight by Control Status")
    ax.legend(loc="lower right")

    return ax


def plot_dose_per_kg_vs_weight(
    df: pd.DataFrame,
    model: AllometricModel,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """
    Plot dose per kg vs weight - the key clinical insight.

    Graph 2: Shows smaller kittens need MORE mcg/kg.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 7))

    # Plot scatter points colored by control status
    for control, color in CONTROL_COLORS.items():
        subset = df[df["Control"] == control]
        if len(subset) > 0:
            ax.scatter(
                subset["Weight"],
                subset["dose_per_kg"],
                c=color,
                label=CONTROL_LABELS[control],
                alpha=0.7,
                edgecolors="white",
                linewidth=0.5,
                s=60,
            )

    # Plot fitted curve (dose per kg)
    w_range = np.linspace(df["Weight"].min() * 0.9, df["Weight"].max() * 1.1, 100)
    dose_per_kg = model.predict_per_kg(w_range)

    ax.plot(w_range, dose_per_kg, color="black", linewidth=2, label="Optimal curve")

    # Add equation text
    eq_text = f"Dose/kg = {model.a:.1f} × W^{model.b - 1:.2f}"
    ax.text(
        0.95, 0.95, eq_text,
        transform=ax.transAxes,
        fontsize=11,
        verticalalignment="top",
        horizontalalignment="right",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    ax.set_xlabel("Weight (kg)")
    ax.set_ylabel("Dose per kg (mcg/kg/day)")
    ax.set_title("Dose per kg vs Weight: Smaller Kittens Need Higher mcg/kg")
    ax.legend(loc="upper right")

    return ax


def plot_dose_per_kg_vs_age(
    df: pd.DataFrame,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """
    Plot dose per kg vs age.

    Graph 3: Shows temporal progression of dose requirements.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 7))

    # Filter to rows with valid age
    plot_df = df.dropna(subset=["Age"])

    # Plot scatter points colored by control status
    for control, color in CONTROL_COLORS.items():
        subset = plot_df[plot_df["Control"] == control]
        if len(subset) > 0:
            ax.scatter(
                subset["Age"],
                subset["dose_per_kg"],
                c=color,
                label=CONTROL_LABELS[control],
                alpha=0.7,
                edgecolors="white",
                linewidth=0.5,
                s=60,
            )

    ax.set_xlabel("Age (days)")
    ax.set_ylabel("Dose per kg (mcg/kg/day)")
    ax.set_title("Dose per kg vs Age by Control Status")
    ax.legend(loc="upper right")

    return ax


def plot_individual_trajectories(
    df: pd.DataFrame,
    ax: Optional[plt.Axes] = None,
    highlight_controlled: bool = True,
) -> plt.Axes:
    """
    Plot individual kitten dose trajectories over time.

    Graph 4: Shows longitudinal treatment patterns.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 7))

    # Get unique kitten identifiers (use first column which is Animal ID)
    id_col = df.columns[0] if "Animal ID" not in df.columns else "Animal ID"

    # Filter to kittens with multiple observations and valid age
    plot_df = df.dropna(subset=["Age"])
    kitten_counts = plot_df[id_col].value_counts()
    multi_visit_kittens = kitten_counts[kitten_counts >= 3].index

    cmap = plt.cm.tab20
    for i, kitten_id in enumerate(multi_visit_kittens[:15]):  # Limit to 15 for readability
        kitten_data = plot_df[plot_df[id_col] == kitten_id].sort_values("Age")

        # Use different style for controlled vs not
        if highlight_controlled:
            controlled_mask = kitten_data["Control"] == 1
            # Plot controlled points with marker
            ax.plot(
                kitten_data["Age"],
                kitten_data["dose_per_kg"],
                color=cmap(i % 20),
                alpha=0.6,
                linewidth=1.5,
            )
            # Mark controlled observations
            controlled_data = kitten_data[controlled_mask]
            ax.scatter(
                controlled_data["Age"],
                controlled_data["dose_per_kg"],
                color=cmap(i % 20),
                marker="o",
                s=80,
                edgecolors="black",
                linewidth=1,
                zorder=5,
            )
        else:
            ax.plot(
                kitten_data["Age"],
                kitten_data["dose_per_kg"],
                color=cmap(i % 20),
                alpha=0.7,
                linewidth=1.5,
                marker="o",
                markersize=4,
            )

    # Add legend for controlled marker
    if highlight_controlled:
        controlled_marker = plt.Line2D(
            [], [],
            color="gray",
            marker="o",
            linestyle="None",
            markersize=8,
            markeredgecolor="black",
            label="Controlled (status=1)",
        )
        ax.legend(handles=[controlled_marker], loc="upper right")

    ax.set_xlabel("Age (days)")
    ax.set_ylabel("Dose per kg (mcg/kg/day)")
    ax.set_title("Individual Kitten Dosing Trajectories Over Time")

    return ax


def plot_control_distribution(
    df: pd.DataFrame,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """
    Plot distribution of control status by dose range.

    Graph 5: Shows the dosing "sweet spot" for control.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 7))

    # Create dose bins
    df = df.copy()
    df["dose_bin"] = pd.cut(
        df["dose_per_kg"],
        bins=[0, 15, 25, 35, 45, 60, 200],
        labels=["<15", "15-25", "25-35", "35-45", "45-60", ">60"],
    )

    # Calculate proportions
    pivot = df.groupby(["dose_bin", "Control"]).size().unstack(fill_value=0)
    pivot_pct = pivot.div(pivot.sum(axis=1), axis=0) * 100

    # Plot stacked bar
    bottom = np.zeros(len(pivot_pct))
    for control in sorted(CONTROL_COLORS.keys()):
        if control in pivot_pct.columns:
            ax.bar(
                pivot_pct.index,
                pivot_pct[control],
                bottom=bottom,
                color=CONTROL_COLORS[control],
                label=CONTROL_LABELS[control],
                edgecolor="white",
                linewidth=0.5,
            )
            bottom += pivot_pct[control].values

    ax.set_xlabel("Dose Range (mcg/kg/day)")
    ax.set_ylabel("Percentage of Observations")
    ax.set_title("Control Status Distribution by Dose Range")
    ax.legend(loc="upper right", title="Control Status")
    ax.set_ylim(0, 100)

    return ax


def plot_spaghetti(
    df: pd.DataFrame,
    model: MixedAllometricModel,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """
    Spaghetti plot: each animal's dose-weight trajectory as a connected line.

    Population curve overlaid for controlled cases.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 7))

    id_col = "Animal_ID" if "Animal_ID" in df.columns else (
        "Animal ID" if "Animal ID" in df.columns else df.columns[0]
    )

    cmap = plt.cm.tab20
    animals = df[id_col].unique()
    for i, animal in enumerate(animals):
        animal_data = df[df[id_col] == animal].sort_values("Weight")
        if len(animal_data) >= 2:
            ax.plot(
                animal_data["Weight"],
                animal_data["daily_dose_mcg"],
                color=cmap(i % 20),
                alpha=0.4,
                linewidth=1,
            )
        ax.scatter(
            animal_data["Weight"],
            animal_data["daily_dose_mcg"],
            color=cmap(i % 20),
            alpha=0.5,
            s=20,
            zorder=3,
        )

    # Population curve overlay
    w_range = np.linspace(df["Weight"].min() * 0.9, df["Weight"].max() * 1.1, 100)
    pop_pred = model.predict(w_range, controlled=True)
    ax.plot(w_range, pop_pred, color="black", linewidth=2.5, label="Population (controlled)", zorder=5)

    pop_pred_base = model.predict(w_range, controlled=False)
    ax.plot(w_range, pop_pred_base, color="black", linewidth=2.5, linestyle="--", label="Population (baseline)", zorder=5)

    ax.set_xlabel("Weight (kg)")
    ax.set_ylabel("Total Daily Dose (mcg)")
    ax.set_title("Individual Animal Trajectories (Dose vs Weight)")
    ax.legend(loc="lower right")

    return ax


def plot_random_effects(
    model: MixedAllometricModel,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """
    Forest/caterpillar plot of per-animal random intercepts.

    Shows how each animal deviates from the population average.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, max(6, len(model.animal_random_effects) * 0.3)))

    # Sort by random effect value
    sorted_re = sorted(model.animal_random_effects.items(), key=lambda x: x[1])
    names = [x[0] for x in sorted_re]
    values = [x[1] for x in sorted_re]

    y_pos = np.arange(len(names))
    colors = ["#e74c3c" if v < 0 else "#2ecc71" for v in values]

    ax.barh(y_pos, values, color=colors, alpha=0.7, edgecolor="white", height=0.7)
    ax.axvline(x=0, color="black", linewidth=1, linestyle="-")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Random Intercept (log scale)")
    ax.set_title(f"Per-Animal Random Effects (ICC = {model.icc:.2f})")

    return ax


def plot_model_comparison(
    old_model: AllometricModel,
    mixed_model: MixedAllometricModel,
    df: pd.DataFrame,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """
    Side-by-side comparison of old (controlled-only) vs mixed model curves.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 7))

    # Plot data points (controlled only, for fair comparison)
    controlled = df[df["Control"] == 1]
    ax.scatter(
        controlled["Weight"],
        controlled["daily_dose_mcg"],
        c="#2ecc71",
        alpha=0.5,
        edgecolors="white",
        linewidth=0.5,
        s=60,
        label="Controlled obs.",
    )

    # Curves
    w_range = np.linspace(df["Weight"].min() * 0.9, df["Weight"].max() * 1.1, 100)

    old_pred = old_model.predict(w_range)
    mixed_pred = mixed_model.predict(w_range, controlled=True)

    ax.plot(w_range, old_pred, color="#3498db", linewidth=2, label=f"Original (n={old_model.n_observations})")
    ax.plot(w_range, mixed_pred, color="#e74c3c", linewidth=2, label=f"Mixed model (n={mixed_model.n_observations})")

    # CI for mixed model
    _, lower, upper = mixed_model.predict_with_ci(w_range)
    ax.fill_between(w_range, lower, upper, alpha=0.15, color="#e74c3c")

    ax.set_xlabel("Weight (kg)")
    ax.set_ylabel("Total Daily Dose (mcg)")
    ax.set_title("Model Comparison: Original vs Mixed-Effects")
    ax.legend(loc="lower right")

    return ax


def plot_control_rate_by_weight(
    df: pd.DataFrame,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot control rate by weight bin – shows 0% control in smallest kittens."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))

    from simic_combine.data import get_binned_control_stats

    binned = get_binned_control_stats(df)

    # Bar plot of control rate
    colors = ["#e74c3c" if rate < 0.35 else "#f39c12" if rate < 0.5 else "#2ecc71" for rate in binned["control_rate"]]

    bars = ax.bar(binned["bin_label"], binned["control_rate"] * 100, color=colors, edgecolor="white", linewidth=1)
    # Annotate with n
    for bar, row in zip(bars, binned.itertuples()):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 1,
            f"{int(row.n_controlled)}/{int(row.n_total)}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_xlabel("Weight bin")
    ax.set_ylabel("Controlled (%)")
    ax.set_title("Control rate by weight: 0% controlled in 0-1 kg kittens")
    ax.set_ylim(0, 100)
    ax.axhline(50, color="gray", linestyle="--", alpha=0.5)

    # Highlight 0-1kg bin
    ax.annotate(
        "No controlled cases\nbelow 1 kg\n– suggests underdosing",
        xy=(0, 0),
        xytext=(0.5, 30),
        arrowprops=dict(arrowstyle="->", color="red"),
        fontsize=10,
        color="red",
        ha="center",
    )

    return ax


def plot_binned_medians(
    df: pd.DataFrame,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot median controlled dose_per_kg by weight bin – empirical evidence for allometry."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))

    from simic_combine.data import get_binned_control_stats

    binned = get_binned_control_stats(df)
    # Filter to bins with controlled data
    valid = binned.dropna(subset=["median_dose_per_kg_controlled"])

    ax.errorbar(
        valid["mean_weight_controlled"],
        valid["median_dose_per_kg_controlled"],
        xerr=None,
        yerr=None,
        fmt="o-",
        color="#2c3e50",
        ecolor="#95a5a6",
        elinewidth=2,
        markersize=8,
        capsize=4,
        label="Median controlled dose/kg",
    )

    # Also plot individual controlled points faintly
    controlled = df[df["Control"] == 1]
    ax.scatter(
        controlled["Weight"],
        controlled["dose_per_kg"],
        color="#2ecc71",
        alpha=0.3,
        s=30,
        label="Controlled observations",
    )

    ax.set_xlabel("Weight (kg)")
    ax.set_ylabel("Dose per kg (mcg/kg/day) – controlled visits")
    ax.set_title("Smaller kittens need higher mcg/kg (empirical medians)")
    ax.legend()

    # Annotate values
    for _, row in valid.iterrows():
        ax.text(
            row["mean_weight_controlled"] + 0.05,
            row["median_dose_per_kg_controlled"] + 2,
            f'{row["median_dose_per_kg_controlled"]:.0f}',
            fontsize=9,
        )

    return ax


def plot_first_controlled_regression(
    df_first: pd.DataFrame,
    model: "AllometricModel",
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot first controlled per animal with corrected model fit."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 7))

    ax.scatter(
        df_first["Weight"],
        df_first["daily_dose_mcg"],
        c="#34495e",
        alpha=0.7,
        s=80,
        edgecolors="white",
        linewidth=0.8,
        label=f"First controlled per animal (n={len(df_first)})",
    )

    w_range = np.linspace(df_first["Weight"].min() * 0.8, df_first["Weight"].max() * 1.1, 100)
    pred, lower, upper = model.predict_with_ci(w_range)

    ax.plot(w_range, pred, color="#c0392b", linewidth=2, label=f'Corrected: {model.a:.0f}×W^{model.b:.2f}')
    ax.fill_between(w_range, lower, upper, color="#c0392b", alpha=0.15, label="95% CI")

    # Also show constant-dose line (median total dose)
    median_dose = float(df_first["daily_dose_mcg"].median())
    ax.axhline(median_dose, color="gray", linestyle="--", label=f"Median total dose = {median_dose:.0f} mcg")

    ax.set_xlabel("Weight (kg)")
    ax.set_ylabel("Total Daily Dose (mcg) – first controlled")
    ax.set_title(f"Corrected model avoids pseudoreplication\nb={model.b:.2f}, p={model.log_p_value:.3f}, R²_log={model.r_squared_log:.2f}")
    ax.legend()

    return ax


def plot_corrected_comparison(
    corrected_model: "CorrectedAllometricModel",
    df: pd.DataFrame,
    ax: Optional[plt.Axes] = None,
    original_model: "AllometricModel | None" = None,
    mixed_model: "MixedAllometricModel | None" = None,
) -> plt.Axes:
    """Plot corrected model vs empirical medians – no incorrect models."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 7))

    controlled = df[df["Control"] == 1]
    ax.scatter(
        controlled["Weight"],
        controlled["dose_per_kg"],
        c="#1a7a4b",
        alpha=0.35,
        s=40,
        label="Controlled visits",
    )

    w_range = np.linspace(df["Weight"].min() * 0.9, df["Weight"].max() * 1.1, 100)

    ax.plot(
        w_range,
        corrected_model.predict_per_kg(w_range),
        color="#8c2f24",
        linewidth=2.5,
        label=f'Corrected: {corrected_model.a:.0f}×W^{corrected_model.b - 1:.2f} (n={corrected_model.n_observations}, p={corrected_model.log_p_value:.3f})',
    )
    pred, lower, upper = corrected_model.predict_with_ci(w_range)
    # per-kg CI
    lower_perkg = lower / w_range
    upper_perkg = upper / w_range
    ax.fill_between(w_range, lower_perkg, upper_perkg, color="#8c2f24", alpha=0.12)

    # Add empirical medians
    from simic_combine.data import get_binned_control_stats

    binned = get_binned_control_stats(df)
    valid = binned.dropna(subset=["median_dose_per_kg_controlled"])
    ax.scatter(
        valid["mean_weight_controlled"],
        valid["median_dose_per_kg_controlled"],
        color="black",
        s=100,
        marker="D",
        label="Binned median controlled",
        zorder=5,
    )

    ax.set_xlabel("Weight (kg)")
    ax.set_ylabel("Dose per kg (mcg/kg/day)")
    ax.set_title("Model Comparison: Corrected model + empirical medians")
    ax.legend(loc="upper right", fontsize=9)

    return ax


def plot_individual_variability(
    mixed_controlled_model: "MixedAllometricModel",
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Show large between-animal variation captured by random intercepts."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))

    # Reuse random effects plot but emphasize constant dose idea
    sorted_re = sorted(mixed_controlled_model.animal_random_effects.items(), key=lambda x: x[1])
    names = [x[0] for x in sorted_re]
    values = [x[1] for x in sorted_re]

    y_pos = np.arange(len(names))
    colors = ["#c0392b" if v < -0.3 else "#27ae60" if v > 0.3 else "#95a5a6" for v in values]

    ax.barh(y_pos, values, color=colors, alpha=0.7, edgecolor="white", height=0.7)
    ax.axvline(x=0, color="black", linewidth=1, linestyle="-")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Random Intercept (log scale) – animal-specific dose adjustment")
    ax.set_title(
        f"Individual variation dominates (ICC={mixed_controlled_model.icc:.2f}, "
        f"b={mixed_controlled_model.b:.2f} p=ns)\n"
        "Weight explains little after accounting for animal"
    )

    return ax


def generate_all_figures(
    output_dir: Optional[Path] = None,
    show: bool = True,
    include_mixed: bool = True,
    include_corrected: bool = True,
) -> None:
    """
    Generate all clinical visualization figures.

    Args:
        output_dir: Directory to save figures. If None, only displays.
        show: Whether to display figures interactively.
        include_mixed: Whether to include mixed-model visualizations.
        include_corrected: Whether to include corrected-model visualizations.
    """
    setup_style()

    # Load and prepare data
    from simic_combine.data import (
        normalize_animal_ids,
        get_first_controlled_per_animal,
        get_binned_control_stats,
        get_animal_id_col,
    )
    from simic_combine.model import (
        fit_allometric_model,
        fit_mixed_model,
        fit_mixed_model_controlled_only,
        fit_first_controlled_model,
    )

    df = load_data()
    treatment = get_treatment_data(df)
    controlled = get_controlled_cases(treatment)

    # Fit original model
    model = fit_allometric_model(controlled["Weight"], controlled["daily_dose_mcg"])

    # Print model summary
    print("=" * 60)
    print("ALLOMETRIC MODEL FIT RESULTS")
    print("=" * 60)
    print(f"\n{model.formula_string()}")
    print(f"{model.formula_per_kg_string()}")
    print(f"\nR² = {model.r_squared:.3f}")
    print(f"n = {model.n_observations} controlled observations")
    print(f"Parameters: a = {model.a:.2f} ± {model.a_se:.2f}, b = {model.b:.3f} ± {model.b_se:.3f}")
    print("\nDose Reference Table:")
    print(model.dose_table().to_string(index=False))
    print("=" * 60)

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: Dose vs Weight
    fig1, ax1 = plt.subplots(figsize=(10, 7))
    plot_dose_vs_weight(treatment, model, ax=ax1)
    if output_dir:
        fig1.savefig(output_dir / "fig1_dose_vs_weight.png")
        fig1.savefig(output_dir / "fig1_dose_vs_weight.pdf")

    # Figure 2: Dose/kg vs Weight
    fig2, ax2 = plt.subplots(figsize=(10, 7))
    plot_dose_per_kg_vs_weight(treatment, model, ax=ax2)
    if output_dir:
        fig2.savefig(output_dir / "fig2_dose_per_kg_vs_weight.png")
        fig2.savefig(output_dir / "fig2_dose_per_kg_vs_weight.pdf")

    # Figure 3: Dose/kg vs Age
    fig3, ax3 = plt.subplots(figsize=(10, 7))
    plot_dose_per_kg_vs_age(treatment, ax=ax3)
    if output_dir:
        fig3.savefig(output_dir / "fig3_dose_per_kg_vs_age.png")
        fig3.savefig(output_dir / "fig3_dose_per_kg_vs_age.pdf")

    # Figure 4: Individual Trajectories
    fig4, ax4 = plt.subplots(figsize=(12, 7))
    plot_individual_trajectories(treatment, ax=ax4)
    if output_dir:
        fig4.savefig(output_dir / "fig4_individual_trajectories.png")
        fig4.savefig(output_dir / "fig4_individual_trajectories.pdf")

    # Figure 5: Control Distribution
    fig5, ax5 = plt.subplots(figsize=(10, 7))
    plot_control_distribution(treatment, ax=ax5)
    if output_dir:
        fig5.savefig(output_dir / "fig5_control_distribution.png")
        fig5.savefig(output_dir / "fig5_control_distribution.pdf")

    # Combined summary figure
    fig_summary, axes = plt.subplots(2, 2, figsize=(14, 12))
    plot_dose_vs_weight(treatment, model, ax=axes[0, 0], show_ci=False)
    plot_dose_per_kg_vs_weight(treatment, model, ax=axes[0, 1])
    plot_dose_per_kg_vs_age(treatment, ax=axes[1, 0])
    plot_control_distribution(treatment, ax=axes[1, 1])
    fig_summary.suptitle("Hypothyroid Kitten T4 Dosing Analysis", fontsize=16, fontweight="bold")
    plt.tight_layout()
    if output_dir:
        fig_summary.savefig(output_dir / "summary_figure.png")
        fig_summary.savefig(output_dir / "summary_figure.pdf")

    # Mixed-effects model figures
    mixed_model = None
    if include_mixed:
        mixed_data = get_mixed_model_data(treatment)
        mixed_model = fit_mixed_model(mixed_data)

        print(f"\nMixed model: {mixed_model.formula_string()}")
        print(f"n = {mixed_model.n_observations} observations, {mixed_model.n_animals} animals")
        print(f"ICC = {mixed_model.icc:.3f}")

        # Figure 6: Spaghetti plot
        fig6, ax6 = plt.subplots(figsize=(10, 7))
        plot_spaghetti(mixed_data, mixed_model, ax=ax6)
        if output_dir:
            fig6.savefig(output_dir / "fig6_spaghetti_plot.png")
            fig6.savefig(output_dir / "fig6_spaghetti_plot.pdf")

        # Figure 7: Random effects
        fig7, ax7 = plt.subplots(figsize=(8, max(6, mixed_model.n_animals * 0.3)))
        plot_random_effects(mixed_model, ax=ax7)
        plt.tight_layout()
        if output_dir:
            fig7.savefig(output_dir / "fig7_random_effects.png")
            fig7.savefig(output_dir / "fig7_random_effects.pdf")

        # Figure 8: Model comparison
        fig8, ax8 = plt.subplots(figsize=(10, 7))
        plot_model_comparison(model, mixed_model, treatment, ax=ax8)
        if output_dir:
            fig8.savefig(output_dir / "fig8_model_comparison.png")
            fig8.savefig(output_dir / "fig8_model_comparison.pdf")

    # Corrected model figures
    if include_corrected:
        # Normalize for corrected analysis
        treatment_norm = normalize_animal_ids(treatment)
        controlled_norm = get_controlled_cases(treatment_norm)
        first_controlled = get_first_controlled_per_animal(controlled_norm)

        # First-controlled log-linear model
        corrected_model = fit_first_controlled_model(first_controlled)

        # Mixed controlled-only
        mixed_data = get_mixed_model_data(treatment)
        mixed_controlled_data = mixed_data[mixed_data["is_controlled"] == 1]
        mixed_controlled_model = fit_mixed_model_controlled_only(mixed_controlled_data)

        print(f"\nCorrected model (first-controlled): {corrected_model.formula_string()}")
        print(f"n={corrected_model.n_observations} animals, R²_log={corrected_model.r_squared_log:.3f}, p={corrected_model.log_p_value:.4f}")
        print(f"Mixed controlled-only: b={mixed_controlled_model.b:.3f}, ICC={mixed_controlled_model.icc:.3f}")

        # Fig9: Control rate by weight
        fig9, ax9 = plt.subplots(figsize=(10, 6))
        plot_control_rate_by_weight(treatment_norm, ax=ax9)
        if output_dir:
            fig9.savefig(output_dir / "fig9_control_rate_by_weight.png")
            fig9.savefig(output_dir / "fig9_control_rate_by_weight.pdf")

        # Fig10: Binned medians
        fig10, ax10 = plt.subplots(figsize=(10, 6))
        plot_binned_medians(treatment_norm, ax=ax10)
        if output_dir:
            fig10.savefig(output_dir / "fig10_binned_medians.png")
            fig10.savefig(output_dir / "fig10_binned_medians.pdf")

        # Fig11: First controlled regression
        fig11, ax11 = plt.subplots(figsize=(10, 7))
        plot_first_controlled_regression(first_controlled, corrected_model, ax=ax11)
        if output_dir:
            fig11.savefig(output_dir / "fig11_first_controlled_regression.png")
            fig11.savefig(output_dir / "fig11_first_controlled_regression.pdf")

        # Fig12: Corrected model vs empirical medians (no old incorrect models)
        fig12, ax12 = plt.subplots(figsize=(10, 7))
        plot_corrected_comparison(corrected_model, treatment_norm, ax=ax12)
        if output_dir:
            fig12.savefig(output_dir / "fig12_corrected_comparison.png")
            fig12.savefig(output_dir / "fig12_corrected_comparison.pdf")

        # Fig13: Individual variability
        fig13, ax13 = plt.subplots(figsize=(10, max(6, mixed_controlled_model.n_animals * 0.35)))
        plot_individual_variability(mixed_controlled_model, ax=ax13)
        plt.tight_layout()
        if output_dir:
            fig13.savefig(output_dir / "fig13_individual_variability.png")
            fig13.savefig(output_dir / "fig13_individual_variability.pdf")

    if show:
        plt.show()


def create_interactive_plot(
    output_path: Optional[Path] = None,
    auto_open: bool = False,
    include_corrected: bool = True,
) -> "plotly.graph_objects.Figure":
    """
    Create an interactive Plotly scatter plot with hover information.

    Now includes corrected model (first controlled per animal) and binned medians.

    Args:
        output_path: Path to save HTML file.
        auto_open: Whether to open HTML.
        include_corrected: Whether to include corrected model curve.

    Returns:
        Plotly Figure
    """
    import plotly.graph_objects as go
    from simic_combine.data import (
        normalize_animal_ids,
        get_first_controlled_per_animal,
        get_binned_control_stats,
    )
    from simic_combine.model import fit_first_controlled_model

    # Load and prepare normalized data – only correct analysis
    df = load_data()
    treatment = get_treatment_data(df)
    treatment_norm = normalize_animal_ids(treatment)
    controlled_norm = get_controlled_cases(treatment_norm)
    first_controlled = get_first_controlled_per_animal(controlled_norm)
    corrected_model = fit_first_controlled_model(first_controlled)
    binned = get_binned_control_stats(treatment_norm)

    id_col = df.columns[0] if "Animal ID" not in df.columns else "Animal ID"

    fig = go.Figure()

    control_order = [1, 2, 3, 4, 5]
    plotly_colors = {
        1: "#2ecc71",
        2: "#3498db",
        3: "#e74c3c",
        4: "#9b59b6",
        5: "#f39c12",
    }

    for control in control_order:
        subset = treatment_norm[treatment_norm["Control"] == control].copy()
        if len(subset) == 0:
            continue
        hover_text = []
        for _, row in subset.iterrows():
            animal_id = row.get(id_col, "Unknown")
            weight = row["Weight"]
            age = row.get("Age", None)
            daily_dose = row["daily_dose_mcg"]
            dose_per_kg = row["dose_per_kg"]
            text = f"<b>{animal_id}</b><br>"
            text += f"Weight: {weight:.2f} kg<br>"
            if pd.notna(age):
                text += f"Age: {int(age)} days<br>"
            text += f"Daily Dose: {daily_dose:.0f} mcg<br>"
            text += f"Dose/kg: {dose_per_kg:.0f} mcg/kg<br>"
            text += f"Status: {CONTROL_LABELS.get(control, str(control))}"
            hover_text.append(text)

        fig.add_trace(go.Scatter(
            x=subset["Weight"],
            y=subset["dose_per_kg"],
            mode="markers",
            name=CONTROL_LABELS.get(control, f"Status {control}"),
            marker=dict(
                size=9,
                color=plotly_colors.get(control, "#888888"),
                opacity=0.6,
                line=dict(width=1, color="white"),
            ),
            hovertemplate="%{customdata}<extra></extra>",
            customdata=hover_text,
        ))

    w_range = np.linspace(treatment_norm["Weight"].min() * 0.9, treatment_norm["Weight"].max() * 1.1, 100)

    # Corrected model – only correct model displayed
    corr_dose_per_kg = corrected_model.predict_per_kg(w_range)
    fig.add_trace(go.Scatter(
        x=w_range,
        y=corr_dose_per_kg,
        mode="lines",
        name=f"Model: {corrected_model.a:.0f}×W^{corrected_model.b - 1:.2f} (n={corrected_model.n_observations} animals, p={corrected_model.log_p_value:.3f})",
        line=dict(color="#8c2f24", width=3),
        hovertemplate="Weight: %{x:.2f} kg<br>Predicted: %{y:.0f} mcg/kg<extra></extra>",
    ))

    # Confidence interval band
    pred, lower, upper = corrected_model.predict_with_ci(w_range)
    lower_perkg = lower / w_range
    upper_perkg = upper / w_range
    fig.add_trace(go.Scatter(
        x=np.concatenate([w_range, w_range[::-1]]),
        y=np.concatenate([upper_perkg, lower_perkg[::-1]]),
        fill="toself",
        fillcolor="rgba(140,47,36,0.15)",
        line=dict(color="rgba(0,0,0,0)"),
        hoverinfo="skip",
        showlegend=False,
        name="95% CI",
    ))

    # Binned medians – empirical evidence
    valid = binned.dropna(subset=["median_dose_per_kg_controlled"])
    fig.add_trace(go.Scatter(
        x=valid["mean_weight_controlled"],
        y=valid["median_dose_per_kg_controlled"],
        mode="markers",
        name="Binned median (controlled)",
        marker=dict(size=12, color="black", symbol="diamond", line=dict(width=1, color="white")),
    ))

    fig.update_layout(
        title=dict(
            text=f"<b>Hypothyroid Kitten T4 Dosing – Correct Model</b><br>"
                 f"<sub>Dose = {corrected_model.a:.1f} × Weight^{corrected_model.b:.2f}  (per kg = {corrected_model.a:.1f}×W^{corrected_model.b - 1:.2f}) | "
                 f"R²_log={corrected_model.r_squared_log:.2f}, n={corrected_model.n_observations} independent animals</sub>",
            x=0.5,
            xanchor="center",
        ),
        xaxis=dict(title="Weight (kg)", gridcolor="lightgray"),
        yaxis=dict(title="Dose per kg (mcg/kg/day)", gridcolor="lightgray"),
        legend=dict(title="Data & Model", yanchor="top", y=0.99, xanchor="right", x=0.99, font=dict(size=10)),
        hovermode="closest",
        template="plotly_white",
        height=640,
        width=920,
    )

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(output_path), auto_open=auto_open)
        print(f"Interactive plot saved to: {output_path}")

    return fig


if __name__ == "__main__":
    generate_all_figures(output_dir=Path("figures"), show=True)
    # Also generate interactive plot
    create_interactive_plot(output_path=Path("figures") / "interactive_dose_vs_weight.html")
