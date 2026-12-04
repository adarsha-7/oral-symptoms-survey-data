"""
Reusable preprocessing pipeline for the Paper 2 (oral symptoms) dataset.

Design: every step that learns statistics from data (imputation, encoding,
scaling, feature selection) is split into a `fit_*` and `transform_*` pair.
This lets the SAME code be called:
  - once per outer/inner CV fold during nested-CV model selection, fit on
    that fold's training portion only (no leakage), or
  - once on the full training set for the final model fit.

Import this module from the modeling notebook:
    from preprocessing import fit_preprocessor, transform_with_preprocessor
"""

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

RANDOM_STATE = 42

# ---- Column groups (same roles as the original pipeline) -------------------

NOMINAL_COLS = ["c6", "c7", "c8", "b1"]          # mode-imputed, one-hot encoded
BINARY_COLS = ["t1", "t2", "t8", "t12", "t13", "a1", "a2",
               "o10", "h2a", "h7a", "h13a", "h17", "o4", "mhx3"]  # 1/2 -> 1/0
ORDINAL_COLS = ["a4", "d7", "o9", "mhx1", "mhx2", "c9x1"]  # MICE'd, left as ints

# Continuous columns that get MICE (includes b14, which previously used KNN)
CONTINUOUS_COLS = ["age", "c4", "t3", "d1", "d2", "d3", "d4",
                    "sedentary_minutes", "m11", "m12", "m14", "m15",
                    "b8", "glucose", "bmi", "avg_sbp", "avg_dbp", "avg_hr",
                    "smoking_duration", "b14"]

OUTCOME_COL = "o6"
WEIGHT_COL = "wstep1"
ID_COLS = ["psu"]  # kept for grouping only, dropped before modeling


# ---- Step: recode sentinel missing codes -----------------------------------

def recode_missing(df, categorical_count_cols):
    df = df.copy()
    df[categorical_count_cols] = df[categorical_count_cols].replace([77, 88, 99], np.nan)
    return df


# ---- Step: derived variables + skip logic (unchanged, deterministic) ------

def add_derived_and_skip_logic(df_selected, df_raw):
    """Unchanged from the original pipeline: BMI, averaged BP/HR, merged
    glucose, sedentary minutes, smoking duration, and skip-logic recoding.
    Deterministic (no fitted parameters), so safe to run once before the
    train/test split and before any per-fold work."""
    df = df_selected.copy()

    df["bmi"] = df["m12"] / ((df["m11"] / 100) ** 2)
    df["avg_sbp"] = df[["m5a", "m6a"]].mean(axis=1)
    df["avg_dbp"] = df[["m5b", "m6b"]].mean(axis=1)
    df["avg_hr"] = df[["m16b", "m16c"]].mean(axis=1)
    df["glucose"] = np.where(df["b1"] == 2, df["b5"],
                      np.where(df["b1"] == 1, df["b5x"], np.nan))
    df["sedentary_minutes"] = (df["p16a"] * 60) + df["p16b"]
    df["smoking_duration"] = np.where(df["t1"] == 1, df["age"] - df["t3"], 0)

    df = df.drop(columns=["m5a", "m6a", "m5b", "m6b", "m16b", "m16c",
                           "b5", "b5x", "p16a", "p16b"])

    for col in ["h1", "h6", "h12"]:
        df[col] = df_raw[col]

    df.loc[df["t1"] == 1, "t8"] = 1
    df.loc[(df["t1"] == 2) & df["t2"].isna(), "t2"] = 2
    df.loc[(df["t12"] == 2) & df["t13"].isna(), "t13"] = 2

    current_smoker = df["t1"] == 1
    df.loc[~current_smoker, "t3"] = 0
    df["smoking_duration"] = np.where(current_smoker, df["age"] - df["t3"], 0)

    df.loc[(df["a1"] == 2) & df["a2"].isna(), "a2"] = 2
    a4_never_gate = (df["a1"] == 2) | ((df["a1"] == 1) & (df["a2"] == 2))
    df.loc[a4_never_gate & df["a4"].isna(), "a4"] = 0

    df.loc[(df["d1"] == 0) & df["d2"].isna(), "d2"] = 0
    df.loc[(df["d3"] == 0) & df["d4"].isna(), "d4"] = 0
    df.loc[(df["o9"] == 1) & df["o10"].isna(), "o10"] = 2
    df.loc[(df["h1"] == 2) & df["h2a"].isna(), "h2a"] = 2
    df.loc[(df["h6"] == 2) & df["h7a"].isna(), "h7a"] = 2
    df.loc[(df["h12"] == 2) & df["h13a"].isna(), "h13a"] = 2

    df = df.drop(columns=["h1", "h6", "h12"])
    return df


# ---- Step: FIT preprocessing on a training fold ----------------------------

def fit_preprocessor(train_df):
    """Fit every preprocessing step on a training fold (or the full training
    set). Returns a dict of fitted artifacts to be applied with
    `transform_with_preprocessor` to this same fold's train/val, or later to
    the held-out test set."""
    train_df = train_df.copy()

    # 1. MICE: continuous + ordinal columns together (ordinals are coded as
    #    ordered integers, so IterativeImputer treats them as numeric; values
    #    are rounded back to the nearest valid integer after imputation).
    mice_cols = CONTINUOUS_COLS + ORDINAL_COLS
    mice_imputer = IterativeImputer(
        estimator=BayesianRidge(), max_iter=20, random_state=RANDOM_STATE
    )
    mice_imputer.fit(train_df[mice_cols])

    # 2. Nominal categoricals: mode imputation (special case, not MICE'd)
    nominal_modes = train_df[NOMINAL_COLS].mode().iloc[0]

    # 3. Binary columns (1/2 coded): mode imputation before remap
    binary_modes = train_df[BINARY_COLS].mode().iloc[0]

    # Apply 1 & 2 & 3 to get a fully numeric/clean training frame before
    # fitting the encoder and scaler on it.
    train_imputed = _apply_imputation(train_df, mice_imputer, mice_cols,
                                       nominal_modes, binary_modes)

    # 4. One-hot encode nominal columns (fit on train only)
    encoder = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
    encoder.fit(train_imputed[NOMINAL_COLS])

    train_encoded = _encode_nominal(train_imputed, encoder)

    # 5. Scale non-binary/non-dummy columns (continuous + ordinal; b14 included)
    onehot_cols = [c for c in train_encoded.columns if c.startswith(("c6_", "c7_", "c8_", "b1_"))]
    binary_like_cols = BINARY_COLS + ["sex"] + onehot_cols
    non_feature_cols = [OUTCOME_COL, WEIGHT_COL] + ID_COLS
    scale_cols = [c for c in train_encoded.columns
                  if c not in binary_like_cols and c not in non_feature_cols]

    scaler = StandardScaler()
    scaler.fit(train_encoded[scale_cols])

    train_scaled = train_encoded.copy()
    train_scaled[scale_cols] = scaler.transform(train_encoded[scale_cols])

    # 6. Feature selection: RF importance, WEIGHTED by wstep1, select to 90%
    #    cumulative importance (fold-wise — fit fresh on this fold's train set)
    feature_cols = [c for c in train_scaled.columns if c not in non_feature_cols]
    X_train = train_scaled[feature_cols]
    y_train = train_scaled[OUTCOME_COL]
    w_train = train_scaled[WEIGHT_COL]

    rf = RandomForestClassifier(
        n_estimators=100, class_weight="balanced",
        random_state=RANDOM_STATE, n_jobs=-1
    )
    rf.fit(X_train, y_train, sample_weight=w_train)

    importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    cumulative = importances.cumsum()
    n_selected = int(np.searchsorted(cumulative.values, 0.90) + 1)
    selected_features = importances.head(n_selected).index.tolist()

    artifacts = {
        "mice_imputer": mice_imputer,
        "mice_cols": mice_cols,
        "nominal_modes": nominal_modes,
        "binary_modes": binary_modes,
        "encoder": encoder,
        "scaler": scaler,
        "scale_cols": scale_cols,
        "selected_features": selected_features,
        "rf_importances": importances,
    }
    return artifacts


# ---- Step: TRANSFORM any split (train/val/test) using fitted artifacts ----

def transform_with_preprocessor(df, artifacts):
    df = df.copy()
    df_imputed = _apply_imputation(
        df, artifacts["mice_imputer"], artifacts["mice_cols"],
        artifacts["nominal_modes"], artifacts["binary_modes"]
    )
    df_encoded = _encode_nominal(df_imputed, artifacts["encoder"])
    df_scaled = df_encoded.copy()
    df_scaled[artifacts["scale_cols"]] = artifacts["scaler"].transform(
        df_encoded[artifacts["scale_cols"]]
    )
    keep_cols = artifacts["selected_features"] + [OUTCOME_COL, WEIGHT_COL] + ID_COLS
    keep_cols = [c for c in keep_cols if c in df_scaled.columns]
    return df_scaled[keep_cols]


# ---- Internal helpers -------------------------------------------------------

def _apply_imputation(df, mice_imputer, mice_cols, nominal_modes, binary_modes):
    df = df.copy()
    df[mice_cols] = mice_imputer.transform(df[mice_cols])
    # round ordinal columns back to nearest integer (MICE outputs floats)
    for col in ORDINAL_COLS:
        df[col] = df[col].round().astype(int)
    df[NOMINAL_COLS] = df[NOMINAL_COLS].fillna(nominal_modes)
    df[BINARY_COLS] = df[BINARY_COLS].fillna(binary_modes)
    for col in BINARY_COLS:
        df[col] = df[col].map({1: 1, 2: 0}).astype(int)
    return df


def _encode_nominal(df, encoder):
    encoded = pd.DataFrame(
        encoder.transform(df[NOMINAL_COLS]),
        columns=encoder.get_feature_names_out(NOMINAL_COLS),
        index=df.index,
    )
    return pd.concat([df.drop(columns=NOMINAL_COLS), encoded], axis=1)