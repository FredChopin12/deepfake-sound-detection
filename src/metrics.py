"""Evaluation metrics: EER, threshold metrics, bootstrap CI, McNemar test.

Convention: y = 1 is spoof (positive class), a higher score means "more likely spoof".
"""
import numpy as np
from scipy.stats import binomtest, chi2
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, roc_auc_score, roc_curve)


def compute_eer(y, scores):
    """Equal Error Rate: the point where false acceptance (spoof called real)
    equals false rejection (real called spoof). Returns (eer, threshold)."""
    fpr, tpr, thresholds = roc_curve(y, scores)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2), float(thresholds[i])


def threshold_metrics(y, scores, threshold):
    """Metrics that need a hard decision (pred = 1 if score >= threshold)."""
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "f1_macro": f1_score(y, pred, average="macro"),
        "f1_spoof": f1_score(y, pred, pos_label=1),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def bootstrap_ci(y, scores, n_boot=1000, seed=42, alpha=0.05):
    """95% CI of EER and AUC by resampling test clips with replacement."""
    rng = np.random.default_rng(seed)
    eers, aucs = [], []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:  # need both classes
            continue
        eers.append(compute_eer(y[idx], scores[idx])[0])
        aucs.append(roc_auc_score(y[idx], scores[idx]))
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    return {"eer_ci": np.percentile(eers, q).tolist(), "auc_ci": np.percentile(aucs, q).tolist()}


def mcnemar(y, pred_a, pred_b):
    """McNemar test: do models A and B make errors on different clips more than chance?

    b = A right & B wrong, c = A wrong & B right. Exact binomial test when b + c is small.
    """
    a_ok = pred_a == y
    b_ok = pred_b == y
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    if b + c == 0:
        return {"b": b, "c": c, "statistic": 0.0, "p_value": 1.0, "test": "none"}
    if b + c < 25:
        p = binomtest(b, b + c, 0.5).pvalue
        return {"b": b, "c": c, "statistic": float(min(b, c)), "p_value": float(p), "test": "exact"}
    stat = (abs(b - c) - 1) ** 2 / (b + c)  # chi-square with continuity correction
    return {"b": b, "c": c, "statistic": float(stat), "p_value": float(chi2.sf(stat, 1)),
            "test": "chi2_cc"}
