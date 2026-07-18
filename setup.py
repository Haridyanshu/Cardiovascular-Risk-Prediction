"""setup.py – editable install for the cvdrisk package."""

from pathlib import Path
from setuptools import setup, find_packages

long_description = (Path(__file__).parent / "README.md").read_text(encoding="utf-8")

setup(
    name="cvdrisk",
    version="1.0.0",
    description=(
        "Explainable Cardiovascular Risk Prediction using NHANES 2021-2023 "
        "and Ensemble Machine Learning"
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Cardiovascular Risk Prediction Research Team",
    python_requires=">=3.10",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    install_requires=[
        "numpy>=1.26.0",
        "pandas>=2.1.0",
        "scipy>=1.11.0",
        "scikit-learn>=1.3.0",
        "matplotlib>=3.8.0",
        "seaborn>=0.13.0",
        "joblib>=1.3.0",
    ],
    extras_require={
        "full": [
            "xgboost>=2.0.0",
            "lightgbm>=4.1.0",
            "imbalanced-learn>=0.11.0",
            "optuna>=3.4.0",
            "shap>=0.44.0",
            "mlflow>=2.9.0",
            "pyarrow>=14.0.0",
        ],
        "dev": ["pytest>=7.4.0", "black", "isort", "flake8"],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
