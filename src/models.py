"""Imbalanced Fraud Detection ML models (Class-Weighted Logistic Regression, Naive Bayes & Risk Calibration)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_EVAL_PATH = PROJECT_ROOT / "outputs" / "model_evaluation.json"

RISK_CHANNELS = ["Online Web", "Wire Transfer", "Mobile App", "POS Terminal", "ATM"]
RISK_MERCHANTS = ["Digital Goods & Crypto", "Electronics", "Luxury Retail", "Travel", "Grocery", "Dining", "Utilities"]


@dataclass
class WeightedLogisticRegression:
    weights: np.ndarray
    bias: float
    feature_names: list[str]
    mean: np.ndarray
    std: np.ndarray

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = np.clip(((X - self.mean) / self.std) @ self.weights + self.bias, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))

    def predict(self, X: np.ndarray, threshold: float = 0.65) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)


@dataclass
class NaiveBayesClassifier:
    class_priors: np.ndarray
    feature_means: np.ndarray
    feature_vars: np.ndarray
    feature_names: list[str]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        log_probs = []
        for cls_idx in (0, 1):
            mean = self.feature_means[cls_idx]
            var = self.feature_vars[cls_idx]
            prior = np.log(self.class_priors[cls_idx] + 1e-12)
            likelihood = -0.5 * np.sum(np.log(2.0 * np.pi * var) + ((X - mean) ** 2) / var, axis=1)
            log_probs.append(prior + likelihood)
        stacked = np.vstack(log_probs).T
        stacked -= np.max(stacked, axis=1, keepdims=True)
        exp_scores = np.exp(stacked)
        return (exp_scores / np.sum(exp_scores, axis=1, keepdims=True))[:, 1]

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)


@dataclass
class RidgeRiskRegressor:
    weights: np.ndarray
    bias: float
    feature_names: list[str]
    mean: np.ndarray
    std: np.ndarray

    def predict(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean) / self.std) @ self.weights + self.bias


def build_fraud_feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Construct behavioral, spatial, temporal, and categorical features without target leakage."""
    feat = pd.DataFrame(index=df.index)
    feat["Log_Amount"] = np.log1p(df["Amount_USD"].clip(lower=0.0).astype(float))
    feat["Amount_to_Avg_Ratio"] = df["Amount_to_Avg_Ratio"].astype(float)
    feat["Log_Distance_km"] = np.log1p(df["Distance_From_Home_km"].clip(lower=0.0).astype(float))
    feat["Velocity_1h"] = df["Velocity_1h"].astype(float)
    feat["Device_Trust_Score"] = df["Device_Trust_Score"].astype(float)
    feat["Account_Tenure_Months"] = df["Account_Tenure_Months"].astype(float)
    feat["Is_Foreign"] = df["Is_Foreign"].astype(float)
    feat["Is_Night_Tx"] = df["Is_Night_Tx"].astype(float)

    for ch in ("Online Web", "Wire Transfer", "POS Terminal"):
        feat[f"Channel_{ch}"] = (df["Channel"] == ch).astype(float)
    for merch in ("Digital Goods & Crypto", "Electronics", "Luxury Retail", "Grocery"):
        feat[f"Merchant_{merch}"] = (df["Merchant_Category"] == merch).astype(float)

    return feat.to_numpy(dtype=float), list(feat.columns)


def _stratified_split(y: np.ndarray, test_ratio: float = 0.2, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_parts, test_parts = [], []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n_test = max(2, int(round(len(idx) * test_ratio)))
        test_parts.append(idx[:n_test])
        train_parts.append(idx[n_test:])
    train_idx = np.concatenate(train_parts)
    test_idx = np.concatenate(test_parts)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return train_idx, test_idx


def _compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute ROC-AUC via Mann-Whitney U rank statistic."""
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    comparisons = (pos[:, None] > neg[None, :]).astype(float) + 0.5 * (pos[:, None] == neg[None, :]).astype(float)
    return round(float(comparisons.mean()), 4)


def _fit_weighted_logreg(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    lr: float = 0.12,
    epochs: int = 1400,
    l2_reg: float = 2.0,
) -> WeightedLogisticRegression:
    mean = X_train.mean(axis=0)
    std = np.where(X_train.std(axis=0) < 1e-6, 1.0, X_train.std(axis=0))
    X_norm = (X_train - mean) / std
    n_samples, n_features = X_norm.shape

    pos_cnt = max(1.0, float(np.sum(y_train == 1)))
    neg_cnt = max(1.0, float(np.sum(y_train == 0)))
    # Balanced class weight (mildly damped to preserve precision alongside high recall)
    pos_weight = float(np.sqrt(neg_cnt / pos_cnt))
    sample_weights = np.where(y_train == 1, pos_weight, 1.0)

    weights = np.zeros(n_features, dtype=float)
    bias = 0.0
    norm_denom = float(np.sum(sample_weights))

    for _ in range(epochs):
        logits = np.clip(X_norm @ weights + bias, -30.0, 30.0)
        preds = 1.0 / (1.0 + np.exp(-logits))
        weighted_err = sample_weights * (preds - y_train)
        weights -= lr * ((X_norm.T @ weighted_err) / norm_denom + l2_reg * weights / n_samples)
        bias -= lr * float(np.sum(weighted_err) / norm_denom)

    return WeightedLogisticRegression(weights=weights, bias=bias, feature_names=feature_names, mean=mean, std=std)


def _fit_naive_bayes(X_train: np.ndarray, y_train: np.ndarray, feature_names: list[str]) -> NaiveBayesClassifier:
    priors = np.array([np.mean(y_train == 0), np.mean(y_train == 1)], dtype=float)
    means = np.vstack([X_train[y_train == 0].mean(axis=0), X_train[y_train == 1].mean(axis=0)])
    vars_ = np.vstack([X_train[y_train == 0].var(axis=0), X_train[y_train == 1].var(axis=0)]) + 1e-2
    return NaiveBayesClassifier(class_priors=priors, feature_means=means, feature_vars=vars_, feature_names=feature_names)


def _fit_ridge_regressor(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    alpha: float = 20.0,
) -> RidgeRiskRegressor:
    mean = X_train.mean(axis=0)
    std = np.where(X_train.std(axis=0) < 1e-6, 1.0, X_train.std(axis=0))
    X_norm = (X_train - mean) / std
    y_mean = float(y_train.mean())
    weights = np.linalg.solve(X_norm.T @ X_norm + alpha * np.eye(X_norm.shape[1]), X_norm.T @ (y_train - y_mean))
    return RidgeRiskRegressor(weights=weights, bias=y_mean, feature_names=feature_names, mean=mean, std=std)


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    total = max(1, len(y_true))
    accuracy = round((tp + tn) / total, 4)
    precision = round(tp / max(1, tp + fp), 4)
    recall = round(tp / max(1, tp + fn), 4)
    f1 = round(2 * precision * recall / max(1e-9, precision + recall), 4) if (precision + recall) else 0.0
    roc_auc = _compute_roc_auc(y_true, y_prob)
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def train_and_evaluate_models(
    df: pd.DataFrame,
    output_path: str | Path | None = MODEL_EVAL_PATH,
    seed: int = 42,
) -> dict[str, Any]:
    """Train Class-Weighted Logistic Regression, Naive Bayes, and Ridge Fraud Loss Regressor."""
    X, feature_names = build_fraud_feature_matrix(df)
    y = df["Is_Fraud"].astype(int).to_numpy()
    amounts = df["Amount_USD"].astype(float).to_numpy()

    train_idx, test_idx = _stratified_split(y, test_ratio=0.2, seed=seed)
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    logreg = _fit_weighted_logreg(X_train, y_train, feature_names)
    nb = _fit_naive_bayes(X_train, y_train, feature_names)

    # Tune threshold on train set probabilities using F2 score (prioritizes catching fraud)
    train_probs = logreg.predict_proba(X_train)
    best_thresh, best_f2 = 0.5, -1.0
    for th in np.linspace(0.30, 0.70, 17):
        preds_th = (train_probs >= th).astype(int)
        tp = np.sum((y_train == 1) & (preds_th == 1))
        fp = np.sum((y_train == 0) & (preds_th == 1))
        fn = np.sum((y_train == 1) & (preds_th == 0))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f2 = (5.0 * prec * rec) / max(1e-9, 4.0 * prec + rec)
        if f2 > best_f2:
            best_f2 = f2
            best_thresh = float(th)

    lr_probs_test = logreg.predict_proba(X_test)
    lr_preds_test = (lr_probs_test >= best_thresh).astype(int)
    nb_probs_test = nb.predict_proba(X_test)
    nb_preds_test = (nb_probs_test >= 0.5).astype(int)

    lr_metrics = _classification_metrics(y_test, lr_preds_test, lr_probs_test)
    nb_metrics = _classification_metrics(y_test, nb_preds_test, nb_probs_test)

    # Financial impact evaluation on test set
    test_amounts = amounts[test_idx]
    prevented_fraud_usd = round(float(np.sum(test_amounts[(y_test == 1) & (lr_preds_test == 1)])), 2)
    missed_fraud_usd = round(float(np.sum(test_amounts[(y_test == 1) & (lr_preds_test == 0)])), 2)

    # Ridge Regression: Expected Log Fraud Loss Risk Score (0-100 scale)
    y_loss_train = np.log1p(amounts[train_idx] * y_train)
    y_loss_test = np.log1p(amounts[test_idx] * y_test)
    ridge = _fit_ridge_regressor(X_train, y_loss_train, feature_names, alpha=25.0)
    loss_preds = np.clip(ridge.predict(X_test), 0.0, 10.0)
    mae_loss = round(float(np.mean(np.abs(y_loss_test - loss_preds))), 3)
    rmse_loss = round(float(np.sqrt(np.mean((y_loss_test - loss_preds) ** 2))), 3)
    ss_res = float(np.sum((y_loss_test - loss_preds) ** 2))
    ss_tot = float(np.sum((y_loss_test - np.mean(y_loss_test)) ** 2))
    r2_loss = round(1.0 - ss_res / ss_tot, 4) if ss_tot > 1e-9 else 0.0

    feature_importance = sorted(
        [
            {"feature": name, "weight": round(float(w), 4), "abs_weight": round(abs(float(w)), 4)}
            for name, w in zip(feature_names, logreg.weights)
        ],
        key=lambda row: row["abs_weight"],
        reverse=True,
    )

    evaluation_summary: dict[str, Any] = {
        "classification_task": {
            "target": "Is_Fraud (1 = Fraudulent, 0 = Legitimate)",
            "decision_threshold": round(best_thresh, 2),
            "train_samples": int(len(train_idx)),
            "test_samples": int(len(test_idx)),
            "test_fraud_cases": int(np.sum(y_test == 1)),
            "features_used": feature_names,
            "logistic_regression": lr_metrics,
            "naive_bayes": nb_metrics,
            "financial_impact_test": {
                "prevented_fraud_usd": prevented_fraud_usd,
                "missed_fraud_usd": missed_fraud_usd,
            },
            "top_feature_weights": feature_importance[:12],
        },
        "regression_task": {
            "target": "Log Fraud Exposure Risk (log1p USD loss)",
            "ridge_regression": {
                "mae_log_usd": mae_loss,
                "rmse_log_usd": rmse_loss,
                "r2_score": r2_loss,
            },
        },
    }

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(evaluation_summary, indent=2), encoding="utf-8")

    return {
        "evaluation": evaluation_summary,
        "logistic_regression": logreg,
        "naive_bayes": nb,
        "ridge_regression": ridge,
        "threshold": best_thresh,
    }


def score_single_transaction(
    model_bundle: dict[str, Any],
    amount_usd: float,
    avg_spend_30d_usd: float,
    distance_km: float,
    velocity_1h: int,
    device_trust_score: float,
    account_tenure_months: int,
    is_foreign: bool,
    is_night_tx: bool,
    channel: str,
    merchant_category: str,
) -> dict[str, Any]:
    """Score a single banking transaction for fraud risk probability and alert action."""
    logreg: WeightedLogisticRegression = model_bundle["logistic_regression"]
    threshold: float = model_bundle["threshold"]

    ratio = amount_usd / max(1.0, avg_spend_30d_usd)
    row = [
        float(np.log1p(max(0.0, amount_usd))),
        float(ratio),
        float(np.log1p(max(0.0, distance_km))),
        float(velocity_1h),
        float(device_trust_score),
        float(account_tenure_months),
        1.0 if is_foreign else 0.0,
        1.0 if is_night_tx else 0.0,
        1.0 if channel == "Online Web" else 0.0,
        1.0 if channel == "Wire Transfer" else 0.0,
        1.0 if channel == "POS Terminal" else 0.0,
        1.0 if merchant_category == "Digital Goods & Crypto" else 0.0,
        1.0 if merchant_category == "Electronics" else 0.0,
        1.0 if merchant_category == "Luxury Retail" else 0.0,
        1.0 if merchant_category == "Grocery" else 0.0,
    ]
    prob = float(logreg.predict_proba(np.array([row], dtype=float))[0])
    flagged = prob >= threshold
    return {
        "fraud_probability": round(prob, 4),
        "risk_score_100": round(prob * 100.0, 1),
        "decision": "BLOCK / STEP-UP VERIFY" if flagged else "APPROVE",
        "threshold_used": round(threshold, 2),
    }
