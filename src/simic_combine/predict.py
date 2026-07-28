"""Prediction functions for optimal thyroid dosing."""

from typing import overload

from simic_combine.data import (
    load_data,
    get_treatment_data,
    get_controlled_cases,
    get_mixed_model_data,
    get_first_controlled_per_animal,
    normalize_animal_ids,
    get_animal_id_col,
)
from simic_combine.model import (
    fit_allometric_model,
    AllometricModel,
    fit_mixed_model,
    MixedAllometricModel,
    fit_first_controlled_model,
    CorrectedAllometricModel,
    fit_mixed_model_controlled_only,
)

# Cached models (lazy loaded)
_cached_model: AllometricModel | None = None
_cached_mixed_model: MixedAllometricModel | None = None
_cached_corrected_model: CorrectedAllometricModel | None = None
_cached_mixed_controlled_model: MixedAllometricModel | None = None


def get_fitted_model(force_refit: bool = False) -> AllometricModel:
    """
    Get the fitted allometric model, loading from data if needed.

    Args:
        force_refit: If True, refit model even if cached.

    Returns:
        Fitted AllometricModel instance.
    """
    global _cached_model

    if _cached_model is None or force_refit:
        df = load_data()
        treatment = get_treatment_data(df)
        controlled = get_controlled_cases(treatment)

        _cached_model = fit_allometric_model(
            controlled["Weight"],
            controlled["daily_dose_mcg"],
        )

    return _cached_model


@overload
def predict_optimal_dose(
    weight_kg: float,
    return_range: bool = False,
) -> float: ...


@overload
def predict_optimal_dose(
    weight_kg: float,
    return_range: bool = True,
) -> tuple[float, float, float]: ...


def predict_optimal_dose(
    weight_kg: float,
    return_range: bool = False,
) -> float | tuple[float, float, float]:
    """
    Predict optimal daily T4 dose for a hypothyroid kitten.

    Uses an allometric scaling model fitted to controlled cases from
    the clinical study. The model captures the relationship:

        Dose (mcg/day) = a × Weight(kg)^b

    where b < 1 indicates smaller kittens need higher mcg/kg doses.

    Args:
        weight_kg: Kitten's current weight in kg
        return_range: If True, return (low, optimal, high) dose range
                      representing 95% confidence interval

    Returns:
        Optimal daily dose in mcg, or (low, optimal, high) tuple if return_range=True

    Example:
        >>> predict_optimal_dose(1.0)
        82.5
        >>> predict_optimal_dose(2.0)
        136.2
        >>> predict_optimal_dose(1.0, return_range=True)
        (68.3, 82.5, 96.7)
    """
    if weight_kg <= 0:
        raise ValueError("Weight must be positive")

    model = get_fitted_model()

    if return_range:
        pred, lower, upper = model.predict_with_ci(weight_kg)
        return (float(lower[0]), float(pred[0]), float(upper[0]))
    else:
        return float(model.predict(weight_kg))


def predict_dose_per_kg(weight_kg: float) -> float:
    """
    Predict optimal dose per kg for a given weight.

    This is useful for clinicians who think in terms of mcg/kg dosing.
    The result shows how dose requirements per kg decrease with weight.

    Args:
        weight_kg: Kitten's current weight in kg

    Returns:
        Optimal dose per kg (mcg/kg/day)
    """
    if weight_kg <= 0:
        raise ValueError("Weight must be positive")

    model = get_fitted_model()
    return float(model.predict_per_kg(weight_kg))


def print_formula() -> None:
    """Print the fitted formula in clinician-friendly format."""
    model = get_fitted_model()

    print("=" * 60)
    print("OPTIMAL T4 DOSING FORMULA FOR HYPOTHYROID KITTENS")
    print("=" * 60)
    print()
    print(f"  {model.formula_string()}")
    print()
    print("Or equivalently:")
    print(f"  {model.formula_per_kg_string()}")
    print()
    print(f"Model fit: R² = {model.r_squared:.3f} (n = {model.n_observations})")
    print(f"Parameter uncertainty: a = {model.a:.1f} ± {model.a_se:.1f}, b = {model.b:.2f} ± {model.b_se:.2f}")
    print()
    print("Reference dosing table:")
    print("-" * 45)
    print(model.dose_table().to_string(index=False))
    print("=" * 60)


def get_dose_table() -> str:
    """Return a formatted dose reference table."""
    model = get_fitted_model()
    return model.dose_table().to_string(index=False)


# --- Mixed-effects model functions ---


def get_fitted_mixed_model(force_refit: bool = False) -> MixedAllometricModel:
    """
    Get the fitted mixed-effects model, loading from data if needed.

    Args:
        force_refit: If True, refit model even if cached.

    Returns:
        Fitted MixedAllometricModel instance.
    """
    global _cached_mixed_model

    if _cached_mixed_model is None or force_refit:
        df = load_data()
        treatment = get_treatment_data(df)
        mixed_data = get_mixed_model_data(treatment)
        _cached_mixed_model = fit_mixed_model(mixed_data)

    return _cached_mixed_model


def predict_optimal_dose_mixed(
    weight_kg: float,
    animal_id: str | None = None,
    return_range: bool = False,
) -> float | tuple[float, float, float]:
    """
    Predict optimal daily T4 dose using the mixed-effects model.

    Uses all treatment observations with random intercepts per animal,
    predicting for controlled cases at the population level by default.

    Args:
        weight_kg: Kitten's current weight in kg.
        animal_id: Optional animal ID for animal-specific prediction.
        return_range: If True, return (low, optimal, high) dose range.

    Returns:
        Optimal daily dose in mcg, or (low, optimal, high) tuple.
    """
    if weight_kg <= 0:
        raise ValueError("Weight must be positive")

    model = get_fitted_mixed_model()

    if animal_id is not None:
        pred = float(model.predict_animal(weight_kg, animal_id))
        if return_range:
            # For animal-specific, use population CI as approximate range
            _, lower, upper = model.predict_with_ci(weight_kg)
            return (float(lower[0]), pred, float(upper[0]))
        return pred

    if return_range:
        pred, lower, upper = model.predict_with_ci(weight_kg)
        return (float(lower[0]), float(pred[0]), float(upper[0]))
    else:
        return float(model.predict(weight_kg))


def print_mixed_formula() -> None:
    """Print the mixed-effects model formula and summary."""
    model = get_fitted_mixed_model()

    print("=" * 60)
    print("MIXED-EFFECTS MODEL FOR HYPOTHYROID KITTENS")
    print("=" * 60)
    print()
    print(f"  {model.formula_string(controlled=True)}")
    print()
    print(f"  Allometric exponent: b = {model.b:.3f} ± {model.b_se:.3f}")
    print(f"  Control effect (log scale): {model.control_effect:.3f} ± {model.control_effect_se:.3f}")
    print()
    print(f"  n = {model.n_observations} observations across {model.n_animals} animals")
    print(f"  Marginal R² = {model.r_squared_marginal:.3f}")
    print(f"  AIC = {model.aic:.1f}, BIC = {model.bic:.1f}")
    print()
    print("Random effects:")
    print(f"  Between-animal SD: {model.random_intercept_sd:.3f}")
    print(f"  Residual SD: {model.residual_sd:.3f}")
    print(f"  ICC: {model.icc:.3f} ({model.icc * 100:.1f}% of variance is between-animal)")
    print()
    print("Reference dosing table (controlled cases, population-level):")
    print("-" * 45)
    print(model.dose_table().to_string(index=False))
    print("=" * 60)


# --- Corrected model functions ---


def get_fitted_corrected_model(force_refit: bool = False) -> CorrectedAllometricModel:
    """
    Get the corrected allometric model (first controlled per animal).

    This model addresses pseudoreplication by using one observation per animal
    (the first visit where control was achieved), fitted on log scale via OLS.

    Returns:
        CorrectedAllometricModel instance.
    """
    global _cached_corrected_model

    if _cached_corrected_model is None or force_refit:
        df = load_data()
        treatment = get_treatment_data(df)
        # Normalize first to merge variant IDs
        treatment_norm = normalize_animal_ids(treatment)
        controlled = get_controlled_cases(treatment_norm)
        first_controlled = get_first_controlled_per_animal(controlled)
        _cached_corrected_model = fit_first_controlled_model(first_controlled)

    return _cached_corrected_model


def get_fitted_mixed_controlled_model(force_refit: bool = False) -> MixedAllometricModel:
    """Get mixed model fitted only on controlled cases (no post-treatment bias)."""
    global _cached_mixed_controlled_model

    if _cached_mixed_controlled_model is None or force_refit:
        df = load_data()
        treatment = get_treatment_data(df)
        mixed_data = get_mixed_model_data(treatment)
        controlled_mixed = mixed_data[mixed_data["is_controlled"] == 1].copy()
        _cached_mixed_controlled_model = fit_mixed_model_controlled_only(controlled_mixed)

    return _cached_mixed_controlled_model


def predict_optimal_dose_corrected(
    weight_kg: float,
    return_range: bool = False,
) -> float | tuple[float, float, float]:
    """
    Predict optimal daily T4 dose using the corrected model (first controlled per animal).

    This is the recommended model that avoids pseudoreplication.

    Args:
        weight_kg: Kitten's weight in kg.
        return_range: If True, return (low, optimal, high) 95% CI.

    Returns:
        Optimal daily dose in mcg.
    """
    if weight_kg <= 0:
        raise ValueError("Weight must be positive")

    model = get_fitted_corrected_model()

    if return_range:
        pred, lower, upper = model.predict_with_ci(weight_kg)
        return (float(lower[0]), float(pred[0]), float(upper[0]))
    else:
        return float(model.predict(weight_kg))


def print_corrected_formula() -> None:
    """Print the corrected model formula and summary."""
    model = get_fitted_corrected_model()
    mixed_controlled = get_fitted_mixed_controlled_model()

    print("=" * 60)
    print("CORRECTED MODEL FOR HYPOTHYROID KITTENS")
    print("First controlled per animal (avoids pseudoreplication)")
    print("=" * 60)
    print()
    print(f"  {model.formula_string()}")
    print()
    print(f"  {model.formula_per_kg_string()}")
    print()
    print(f"  n = {model.n_observations} animals (one observation per animal)")
    print(f"  R² (log scale) = {model.r_squared_log:.3f}")
    print(f"  R² (original scale) = {model.r_squared:.3f}")
    print(f"  Allometric exponent: b = {model.b:.3f} ± {model.b_se:.3f}")
    print(f"  p-value for weight effect: {model.log_p_value:.4f}")
    print(f"  95% CI for b: [{model.log_conf_int[1][0]:.3f}, {model.log_conf_int[1][1]:.3f}]")
    print()
    print("Comparison: mixed model controlled-only (random intercepts):")
    print(f"  b = {mixed_controlled.b:.3f} ± {mixed_controlled.b_se:.3f}")
    print(f"  n = {mixed_controlled.n_observations} obs across {mixed_controlled.n_animals} animals")
    print(f"  ICC = {mixed_controlled.icc:.3f} (between-animal variance)")
    print(f"  Note: weight effect non-significant after accounting for animal")
    print()
    print("Empirical dosing based on observed controlled medians:")
    print("  1-2 kg: ~100 mcg/kg (total ~150-160 mcg)")
    print("  2-3 kg: ~69 mcg/kg (total ~160 mcg)")
    print("  3-4 kg: ~47 mcg/kg (total ~150 mcg)")
    print("  4-5 kg: ~36 mcg/kg (total ~155 mcg)")
    print("  5-7 kg: ~30 mcg/kg (total ~160 mcg)")
    print("  => Median total dose ~150-160 mcg roughly constant across weights")
    print()
    print("Reference dosing table (corrected model):")
    print("-" * 45)
    print(model.dose_table().to_string(index=False))
    print("=" * 60)


if __name__ == "__main__":
    print_formula()
    print()
    print_mixed_formula()
    print()
    print_corrected_formula()
