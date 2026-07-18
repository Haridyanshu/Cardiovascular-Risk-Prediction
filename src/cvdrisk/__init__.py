"""
cvdrisk: Explainable Cardiovascular Risk Prediction using NHANES 2021-2023
============================================================================

A research-grade machine learning package for predicting cardiovascular
disease (CVD) risk from NHANES (National Health and Nutrition Examination
Survey) 2021-2023 data, benchmarked against the traditional Framingham
Risk Score and made interpretable via SHAP.

Modules
-------
preprocessing : Data loading, merging, cleaning, imputation, outlier handling
features      : Feature engineering, encoding, scaling
models        : Model training, hyperparameter tuning, imbalance handling
evaluation    : Metrics, statistical tests, Framingham comparison
explainability: SHAP-based global/local interpretability
"""

__version__ = "1.0.0"
__author__ = "Cardiovascular Risk Prediction Research Team"
