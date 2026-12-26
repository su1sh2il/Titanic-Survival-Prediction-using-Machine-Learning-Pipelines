# End-to-End Titanic Survival Prediction Pipeline

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Scientific%20Computing-013243?logo=numpy&logoColor=white)

A clean, production-oriented machine learning pipeline built with `scikit-learn` to predict passenger survival on the Titanic dataset. Rather than applying ad-hoc preprocessing steps, this project encapsulates imputation, categorical encoding, feature scaling, statistical feature selection, and classification inside a single leak-free **`Pipeline`** serialized for downstream inference.

---

## Project Highlights

- **Zero Data Leakage:** All stateful transformations (imputation, encoding, scaling, and $\chi^2$ feature selection) are fit strictly on the training split inside a unified `sklearn.pipeline.Pipeline`.
- **Modular Preprocessing:** Leverages nested `ColumnTransformer` stages to handle heterogeneous numerical and categorical features simultaneously.
- **Reproducible Evaluation:** Benchmarks hold-out test performance alongside 5-fold cross-validation (`cross_val_score`).
- **Integrated Hyperparameter Tuning:** Uses `GridSearchCV` directly over the composite pipeline using double-underscore parameter routing (`trf5__max_depth`).
- **Deployment-Ready Artifact:** Exports the complete fitted workflow as a standalone `pipe.pkl` object via `pickle`, enabling single-call inference on raw DataFrames.

---

## Pipeline Architecture

High-cardinality identifiers and sparse text columns (`PassengerId`, `Name`, `Ticket`, `Cabin`) are dropped prior to splitting. The remaining 7 input features (`Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`) are split **80/20** (`random_state=42`) and passed through a 5-stage pipeline:

```text
Raw Input Data (7 features)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ trf1: ColumnTransformer (Missing Value Imputation)       │
│  • Age [col 2]       → SimpleImputer (strategy='mean')   │
│  • Embarked [col 6]  → SimpleImputer ('most_frequent')   │
│  • Remainder         → passthrough                       │
└──────────────────────────┬───────────────────────────────┘
                           ▼
┌──────────────────────────────────────────────────────────┐
│ trf2: ColumnTransformer (Categorical Encoding)           │
│  • Sex, Embarked [1,6] → OneHotEncoder                   │
│    (sparse_output=False, handle_unknown='ignore')        │
│  • Remainder           → passthrough                     │
└──────────────────────────┬───────────────────────────────┘
                           ▼
┌──────────────────────────────────────────────────────────┐
│ trf3: ColumnTransformer (Feature Scaling)                │
│  • Columns    → MinMaxScaler (range [0, 1])       │
└──────────────────────────┬───────────────────────────────┘
                           ▼
┌──────────────────────────────────────────────────────────┐
│ trf4: Feature Selection                                  │
│  • SelectKBest(score_func=chi2, k=8)                     │
└──────────────────────────┬───────────────────────────────┘
                           ▼
┌──────────────────────────────────────────────────────────┐
│ trf5: Classifier                                         │
│  • DecisionTreeClassifier()                              │
└──────────────────────────┬───────────────────────────────┘
                           ▼
               Prediction (Survived: 0 / 1)
