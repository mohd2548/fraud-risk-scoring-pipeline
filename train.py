import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import(
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from xgboost import XGBClassifier



def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df =df[df["type"].isin(["TRANSFER", "CASH_OUT"])].copy()

    df["hour_of_day"] = (df["step"] % 24).astype("int8")
    df["sender_balance_error"] = (df["oldbalanceOrg"] - df["newbalanceOrig"]) - df["amount"]
    df["receiver_balance_error"] = (df["newbalanceDest"] - df["oldbalanceDest"]) - df["amount"]
    df["is_sender_account_emptied"] = (
            (df["oldbalanceOrg"] > 0) & (df["newbalanceOrig"] == 0)
    ).astype("int8")

    drop_cols = ["nameOrig", "nameDest", "isFlaggedFraud"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    return df


def make_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    binary_cols = [
        col for col in X_train.select_dtypes(include=[np.number]).columns
        if set(X_train[col].dropna().unique()).issubset({0,1})
    ]
    numeric_cols = [
        col for col in X_train.select_dtypes(include=[np.number]).columns
        if col not in binary_cols
    ]
    categorical_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    binary_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer([
        ("num", numeric_pipe, numeric_cols),
        ("bin", binary_pipe, binary_cols),
        ("cat", categorical_pipe, categorical_cols),
    ])


def evaluate_predictions(y_true: pd.Series, y_prob: np.ndarray, threshold: float = 0.5) -> None:
    y_pred = (y_prob >= threshold).astype(int)
    print(f"Threshold: {threshold}")
    print(f"PR-AUC   : {average_precision_score(y_true, y_prob):.4f}")
    print(f"ROC-AUC  : {roc_auc_score(y_true, y_prob):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"F1-Score : {f1_score(y_true, y_pred, zero_division=0):.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))


def main(csv_path: str = "paysim.csv", chunksize: int = 500_000) -> None:
    chunks = []
    for chunk in pd.read_csv(csv_path, chunksize=chunksize, low_memory=False):
        chunks.append(chunk)
    raw_df = pd.concat(chunks, ignore_index=True)
    clean_df = build_features(raw_df)
    X = clean_df.drop(columns=["isFraud"])
    y = clean_df["isFraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    xgb_model = XGBClassifier(
        n_estimators=200,
        learning_rate=0.08,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )

    full_pipeline = Pipeline([
        ("preprocessor", make_preprocessor(X_train)),
        ("model", xgb_model),
    ])

    full_pipeline.fit(X_train, y_train)
    y_test_prob = full_pipeline.predict_proba(X_test)[:, 1]

    for t in [0.3, 0.5, 0.7]:
        evaluate_predictions(y_test, y_test_prob, threshold=t)
        print("-" * 40)

    joblib.dump(full_pipeline, "fraud_detection_xgboost_pipeline.joblib")
    joblib.dump(full_pipeline.named_steps["preprocessor"], "preprocessor.joblib")
    full_pipeline.named_steps["model"].get_booster().save_model("xgb_model.ubj")
    print("Saved pipeline, preprocessor.joblib, and xgb_model.ubj")


if __name__ == "__main__":
    main()



















