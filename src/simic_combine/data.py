"""Data loading and cleaning for hypothyroid kitten study."""

from pathlib import Path
import pandas as pd
import numpy as np

# Animal ID normalization mapping: variant names → canonical names
ANIMAL_ID_NORMALIZATION: dict[str, str | None] = {
    "Bauhaus(Waldorf)": "Waldorf",
    "Pancake Circus aka Kronk": "Kronk",
    "Stratus aka Figaro": "Figaro",
    "Ozzy (oral T3 started)": "Ozzy",
    "Mackere/Hedgie": "Mackerel/Hedgie",
    "Kitten/Hedgie": "Hedgie",
    "Misty OKP": "Misty",
    "# first visits": None,  # Not an animal — drop this row
}

# Control status definitions
CONTROL_STATUS = {
    1: "Controlled (normal TT4, normal TSH)",
    2: "Undertreated (low TT4 and/or high TSH)",
    3: "Overtreated (high TT4, normal TSH)",
    4: "Elevated TT4 and TSH",
    5: "Normal TT4 and elevated TSH",
}


def load_data(filepath: str | Path | None = None) -> pd.DataFrame:
    """
    Load and clean the hypothyroid kitten study data.

    Args:
        filepath: Path to CSV file. If None, uses default data location.

    Returns:
        Cleaned DataFrame with numeric columns and derived features.
    """
    if filepath is None:
        # Default to data directory relative to package
        # __file__ is src/simic_combine/data.py -> go up 3 levels to repo root
        filepath = Path(__file__).parent.parent.parent / "data" / "Hypothyroid kitten study - _Clinical Cases UTD (11_30_25).csv"

    df = pd.read_csv(filepath)

    # Drop the reference range row (row index 0 after header)
    data = df.drop(index=0).copy()

    # Reset index for clean iteration
    data = data.reset_index(drop=True)

    # Convert key columns to numeric
    numeric_cols = ["Weight", "Age ", "T4", "Frequency", "Control"]
    for col in numeric_cols:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    # Rename 'Age ' to 'Age' (has trailing space in CSV)
    if "Age " in data.columns:
        data = data.rename(columns={"Age ": "Age"})

    # Also convert Dosage T4 column (already calculated as mcg/kg)
    if "Dosage T4" in data.columns:
        data["Dosage T4"] = pd.to_numeric(data["Dosage T4"], errors="coerce")

    return data


def get_treatment_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter to treatment observations with valid dose, weight, and control status.

    Args:
        df: Raw dataframe from load_data()

    Returns:
        DataFrame with only valid treatment observations and derived features.
    """
    # Filter to rows where treatment has started (T4 dose > 0)
    treatment = df[df["T4"] > 0].copy()

    # Require weight and control status
    treatment = treatment.dropna(subset=["Weight", "Control"])

    # Calculate daily dose (T4 is single dose, Frequency is times per day)
    # Default frequency to 2 if missing (most common)
    treatment["Frequency"] = treatment["Frequency"].fillna(2)
    treatment["daily_dose_mcg"] = treatment["T4"] * treatment["Frequency"]

    # Calculate dose per kg
    treatment["dose_per_kg"] = treatment["daily_dose_mcg"] / treatment["Weight"]

    # Ensure control is integer
    treatment["Control"] = treatment["Control"].astype(int)

    return treatment


def get_controlled_cases(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter to only controlled (Control=1) cases for model fitting.

    Args:
        df: Treatment dataframe from get_treatment_data()

    Returns:
        DataFrame with only Control=1 observations.
    """
    return df[df["Control"] == 1].copy()


def normalize_animal_ids(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize variant animal ID names to canonical forms.

    Applies ANIMAL_ID_NORMALIZATION mapping and drops rows where the
    canonical name is None (e.g., non-animal entries like '# first visits').

    Args:
        df: DataFrame with 'Animal ID' column.

    Returns:
        DataFrame with normalized animal IDs (rows with None mapping removed).
    """
    id_col = "Animal ID" if "Animal ID" in df.columns else df.columns[0]
    df = df.copy()

    # Strip whitespace from animal IDs
    df[id_col] = df[id_col].astype(str).str.strip()

    # Apply normalization mapping
    df[id_col] = df[id_col].map(lambda x: ANIMAL_ID_NORMALIZATION.get(x, x))

    # Drop rows where animal ID mapped to None
    df = df[df[id_col].notna()].copy()

    return df


def get_mixed_model_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare treatment data for mixed-effects model fitting.

    Takes the output of get_treatment_data() and adds log-transformed
    columns and control status indicator needed for the LMM.

    Args:
        df: Treatment dataframe from get_treatment_data().

    Returns:
        DataFrame with added columns: log_dose, log_weight, is_controlled,
        and normalized Animal_ID.
    """
    id_col = "Animal ID" if "Animal ID" in df.columns else df.columns[0]
    df = normalize_animal_ids(df)

    # Require positive values for log transform
    df = df[(df["daily_dose_mcg"] > 0) & (df["Weight"] > 0)].copy()

    df["log_dose"] = np.log(df["daily_dose_mcg"])
    df["log_weight"] = np.log(df["Weight"])
    df["is_controlled"] = (df["Control"] == 1).astype(int)
    df["Animal_ID"] = df[id_col]

    return df


def get_animal_id_col(df: pd.DataFrame) -> str:
    """Return the column name that holds animal IDs (handles Unnamed: 0)."""
    if "Animal ID" in df.columns:
        return "Animal ID"
    if "Animal_ID" in df.columns:
        return "Animal_ID"
    # First column is animal ID in raw CSV (header is empty)
    return df.columns[0]


def get_first_controlled_per_animal(df: pd.DataFrame) -> pd.DataFrame:
    """
    Get the first controlled observation per animal (chronological).

    This avoids pseudoreplication: each animal contributes one data point
    representing the dose that first achieved biochemical control.

    Args:
        df: Treatment dataframe, ideally already normalized and filtered to controlled.

    Returns:
        DataFrame with one row per animal (first controlled by Age).
    """
    id_col = get_animal_id_col(df)
    # Ensure sorted by age if available, else by index
    if "Age" in df.columns and df["Age"].notna().any():
        sorted_df = df.sort_values(["Age"])
    else:
        sorted_df = df
    # Group and take first
    first = sorted_df.groupby(id_col, as_index=False).first()
    # But groupby first may not preserve all columns correctly if using as_index=False with first?
    # Safer: use idx
    # Let's use explicit idxmin approach when Age present
    if "Age" in df.columns:
        idx = df.groupby(id_col)["Age"].idxmin()
        first = df.loc[idx].copy()
    else:
        first = df.groupby(id_col).first().reset_index()
    return first.reset_index(drop=True)


def get_binned_control_stats(df: pd.DataFrame, bin_edges: list[float] | None = None) -> pd.DataFrame:
    """
    Compute control rate and median controlled dose_per_kg by weight bins.

    Args:
        df: Treatment dataframe with Weight, dose_per_kg, Control columns.
        bin_edges: Edges for weight bins. Defaults to [0,1,2,3,4,5,7].

    Returns:
        DataFrame with columns: bin_low, bin_high, bin_label, n_total, n_controlled,
        control_rate, median_dose_per_kg_controlled, mean_dose_per_kg_controlled,
        median_weight_controlled.
    """
    if bin_edges is None:
        bin_edges = [0, 1, 2, 3, 4, 5, 7]

    rows = []
    for low, high in zip(bin_edges[:-1], bin_edges[1:]):
        sub = df[(df["Weight"] >= low) & (df["Weight"] < high)]
        controlled_sub = sub[sub["Control"] == 1]
        n_total = len(sub)
        n_controlled = len(controlled_sub)
        control_rate = n_controlled / n_total if n_total > 0 else 0.0
        if n_controlled > 0:
            median_dose = float(controlled_sub["dose_per_kg"].median())
            mean_dose = float(controlled_sub["dose_per_kg"].mean())
            median_weight = float(controlled_sub["Weight"].median())
            mean_weight = float(controlled_sub["Weight"].mean())
            median_total_dose = float(controlled_sub["daily_dose_mcg"].median())
        else:
            median_dose = np.nan
            mean_dose = np.nan
            median_weight = np.nan
            mean_weight = np.nan
            median_total_dose = np.nan

        rows.append({
            "bin_low": low,
            "bin_high": high,
            "bin_label": f"{low}-{high} kg",
            "n_total": n_total,
            "n_controlled": n_controlled,
            "control_rate": control_rate,
            "median_dose_per_kg_controlled": median_dose,
            "mean_dose_per_kg_controlled": mean_dose,
            "median_weight_controlled": median_weight,
            "mean_weight_controlled": mean_weight,
            "median_total_dose_controlled": median_total_dose,
        })

    return pd.DataFrame(rows)


def get_summary_stats(df: pd.DataFrame) -> dict:
    """
    Compute summary statistics for the treatment data.

    Args:
        df: Treatment dataframe from get_treatment_data()

    Returns:
        Dictionary of summary statistics.
    """
    id_col = get_animal_id_col(df)
    n_kittens = df[id_col].nunique()
    n_observations = len(df)

    control_counts = df["Control"].value_counts().sort_index()

    return {
        "n_kittens": n_kittens,
        "n_observations": n_observations,
        "control_distribution": control_counts.to_dict(),
        "weight_range": (df["Weight"].min(), df["Weight"].max()),
        "age_range": (df["Age"].min(), df["Age"].max()) if "Age" in df.columns else None,
        "dose_per_kg_range": (df["dose_per_kg"].min(), df["dose_per_kg"].max()),
    }
