"""Kitten hypothyroid dosing prediction using allometric scaling."""

from simic_combine.predict import predict_optimal_dose, predict_optimal_dose_mixed, predict_optimal_dose_corrected
from simic_combine.model import (
    fit_allometric_model,
    AllometricModel,
    fit_mixed_model,
    MixedAllometricModel,
    fit_first_controlled_model,
    fit_mixed_model_controlled_only,
    fit_loglinear_model,
    CorrectedAllometricModel,
)

__version__ = "0.1.0"
__all__ = [
    "predict_optimal_dose",
    "predict_optimal_dose_mixed",
    "predict_optimal_dose_corrected",
    "fit_allometric_model",
    "AllometricModel",
    "fit_mixed_model",
    "MixedAllometricModel",
    "fit_first_controlled_model",
    "fit_mixed_model_controlled_only",
    "fit_loglinear_model",
    "CorrectedAllometricModel",
]
