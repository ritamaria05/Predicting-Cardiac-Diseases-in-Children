"""
Modeling setup:
1. Load data/UCMF_analysis.csv and verify target completeness.
2. Drop redundant high-cardinality columns (motivo_2, convenio) in favor of their
   grouped counterparts (motivo2_grupo, convenio_grupo).
3. Create and save a reproducible 80/20 stratified split:
   - data/UCMF_train.csv
   - data/UCMF_test.csv
4. Expose reusable feature lists and a leak-free scikit-learn ColumnTransformer
   for Decision Tree, Random Forest, and downstream models.
"""
import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_PATH = os.path.join(ROOT, "data", "UCMF_analysis.csv")
TRAIN_PATH = os.path.join(ROOT, "data", "UCMF_train.csv")
TEST_PATH = os.path.join(ROOT, "data", "UCMF_test.csv")

TARGET = "normal_x_anormal"
POSITIVE = "ANORMAL"
NEGATIVE = "NORMAL"
RANDOM_STATE = 42
TEST_SIZE = 0.20

# High-cardinality originals replaced by their grouped versions in add_features.py
DROP_REDUNDANT = ["motivo_2", "convenio"]

NUMERICAL_FEATURES = [
    "idade", "peso", "altura", "imc", "fc",
    "pa_sistolica", "pa_diastolica",
    "haz", "waz", "bmiz", "whz",
]

CATEGORICAL_FEATURES = [
    "sexo", "age_group", "growth_ref",
    "pulsos", "b2", "sopro",
    "hda_1", "hda_2", "sintomas",
    "motivo_1", "motivo2_grupo", "convenio_grupo",
    "ppa", "bp_cat", "bmi_cat", "whz_cat",
]

MODEL_NUMERICAL = ["idade", "fc", "bmiz", "haz"]

MODEL_CATEGORICAL = ["sexo", "sopro", "b2", "pulsos", "sintomas", "motivo2_grupo", "convenio_grupo"]

EXAM_FEATURES = ["pulsos", "b2", "sopro"]

def add_in_memory_features(df: pd.DataFrame) -> pd.DataFrame:
    """Optional grouped murmur column matching bivariate analysis."""
    out = df.copy()
    if "sopro" in out.columns:
        out["sopro_grouped"] = out["sopro"].replace({
            "DIASTOLICO": "DIASTOLICO OU MISTO",
            "SISTOLICO E DIASTOLICO": "DIASTOLICO OU MISTO",
        })
    return out


def build_preprocessor(num_cols=None, cat_cols=None) -> ColumnTransformer:
    """Leak-free preprocessor:
    - Numerical: training-median imputation + binary missingness indicators.
    - Categorical: explicit 'MISSING' level + OneHotEncoder.
    """
    num_cols = NUMERICAL_FEATURES if num_cols is None else num_cols
    cat_cols = CATEGORICAL_FEATURES if cat_cols is None else cat_cols

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def map_transformed_to_parent(feature_names, num_cols=None, cat_cols=None):
    """Map every transformed column name (OHE dummies or missingness indicators)
    back to its original parent feature name for aggregated feature importance."""
    num_cols = NUMERICAL_FEATURES if num_cols is None else num_cols
    cat_cols = sorted(CATEGORICAL_FEATURES if cat_cols is None else cat_cols, key=len, reverse=True)

    parents = []
    for name in feature_names:
        if name.startswith("num__missingindicator_"):
            raw = name.replace("num__missingindicator_", "", 1)
            parents.append(f"{raw} (missing flag)")
        elif name.startswith("num__"):
            parents.append(name.replace("num__", "", 1))
        elif name.startswith("cat__"):
            raw = name.replace("cat__", "", 1)
            matched = next((c for c in cat_cols if raw.startswith(c + "_")), raw)
            parents.append(matched)
        else:
            parents.append(name)
    return parents


def load_splits():
    """Convenience loader for downstream modeling scripts."""
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    X_train = train_df.drop(columns=[TARGET])
    y_train = (train_df[TARGET] == POSITIVE).astype(int)
    X_test = test_df.drop(columns=[TARGET])
    y_test = (test_df[TARGET] == POSITIVE).astype(int)
    return X_train, y_train, X_test, y_test


def main():
    df = pd.read_csv(DATA_PATH)
    assert df[TARGET].isna().sum() == 0, "Unexpected missing values in target!"

    drop_cols = [c for c in DROP_REDUNDANT if c in df.columns]
    df_model = df.drop(columns=drop_cols)

    expected_cols = set(NUMERICAL_FEATURES + CATEGORICAL_FEATURES + [TARGET])
    actual_cols = set(df_model.columns)
    assert expected_cols == actual_cols, (
        f"Column mismatch! Extra: {actual_cols - expected_cols}, Missing: {expected_cols - actual_cols}"
    )

    train_df, test_df = train_test_split(
        df_model,
        test_size=TEST_SIZE,
        stratify=df_model[TARGET],
        random_state=RANDOM_STATE,
    )

    train_df.to_csv(TRAIN_PATH, index=False)
    test_df.to_csv(TEST_PATH, index=False)

    print(f"Loaded {DATA_PATH}: {len(df)} rows, {df.shape[1]} columns")
    print(f"Dropped high-cardinality redundant columns: {drop_cols}")
    print(f"Saved train split: {TRAIN_PATH} ({len(train_df)} rows, "
          f"ANORMAL={(train_df[TARGET] == POSITIVE).mean() * 100:.2f}%)")
    print(f"Saved test split : {TEST_PATH} ({len(test_df)} rows, "
          f"ANORMAL={(test_df[TARGET] == POSITIVE).mean() * 100:.2f}%)")

    # Dry-run preprocessor verification
    X_train, y_train, X_test, y_test = load_splits()
    prep = build_preprocessor()
    X_tr_enc = prep.fit_transform(X_train)
    X_te_enc = prep.transform(X_test)
    feat_names = prep.get_feature_names_out()
    parents = map_transformed_to_parent(feat_names)

    assert not np.isnan(X_tr_enc).any() and not np.isnan(X_te_enc).any(), "NaNs remain after preprocessing!"
    print(f"\nPreprocessor dry-run OK:")
    print(f"  Input features : {X_train.shape[1]} ({len(NUMERICAL_FEATURES)} numerical, {len(CATEGORICAL_FEATURES)} categorical)")
    print(f"  Encoded matrix : train={X_tr_enc.shape}, test={X_te_enc.shape}")
    print(f"  Unique mapped parent groups: {len(set(parents))}")


if __name__ == "__main__":
    main()