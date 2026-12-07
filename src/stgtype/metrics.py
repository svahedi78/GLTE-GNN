"""Explicit fixed-label multiclass OvR metrics and calibration diagnostics."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score, log_loss)


def evaluate(y, probability, class_names):
    y, p = np.asarray(y), np.asarray(probability, dtype=float)
    classes = len(class_names)
    if p.shape != (len(y), classes) or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1, atol=1e-5):
        raise ValueError("Invalid probability matrix")
    # Float32 softmax rounding must not trigger float64 sklearn sum warnings.
    p = p / p.sum(1, keepdims=True)
    pred = p.argmax(1)
    label_ids = np.arange(classes)
    binary = np.eye(classes)[y]
    result = {"accuracy": float(accuracy_score(y, pred)),
              "log_loss": float(log_loss(y, p, labels=label_ids)),
              "multiclass_brier": float(np.mean(np.sum((binary - p) ** 2, axis=1)))}
    for average in ("macro", "weighted", "micro"):
        precision, recall, f1, _ = precision_recall_fscore_support(y, pred, labels=label_ids, average=average, zero_division=0)
        result.update({f"{average}_precision": float(precision), f"{average}_recall": float(recall), f"{average}_f1": float(f1)})
    per_class = []
    pr, re, f1, support = precision_recall_fscore_support(y, pred, labels=label_ids, zero_division=0)
    aucs, aps = [], []
    cm = confusion_matrix(y, pred, labels=label_ids)
    for i, name in enumerate(class_names):
        valid = 0 < binary[:, i].sum() < len(y)
        auroc = float(roc_auc_score(binary[:, i], p[:, i])) if valid else None
        ap = float(average_precision_score(binary[:, i], p[:, i])) if valid else None
        if valid:
            aucs.append(auroc)
            aps.append(ap)
        fp = int(cm[:, i].sum() - cm[i, i]); negatives = len(y) - int(support[i])
        per_class.append({"class": name, "precision": float(pr[i]), "recall": float(re[i]), "f1": float(f1[i]),
                          "support": int(support[i]), "ovr_auroc": auroc, "ovr_average_precision": ap,
                          "false_positive_rate": fp / negatives if negatives else None})
    result["macro_ovr_auroc_present_classes"] = float(np.mean(aucs)) if aucs else None
    result["macro_ovr_average_precision_present_classes"] = float(np.mean(aps)) if aps else None
    result["auroc_defined_classes"] = len(aucs)
    result["micro_ovr_auroc"] = float(roc_auc_score(binary.ravel(), p.ravel()))
    result["micro_ovr_average_precision"] = float(average_precision_score(binary.ravel(), p.ravel()))
    confidence = p.max(1)
    ece = 0.0
    for lower, upper in zip(np.linspace(0, 1, 16)[:-1], np.linspace(0, 1, 16)[1:]):
        chosen = (confidence >= lower) & (confidence < upper if upper < 1 else confidence <= upper)
        if chosen.any():
            ece += chosen.mean() * abs((pred[chosen] == y[chosen]).mean() - confidence[chosen].mean())
    result["ece_15_equal_width_bins"] = float(ece)
    benign = [i for i, name in enumerate(class_names) if name.casefold() in {"benign", "normal"}]
    if len(benign) == 1:
        b = benign[0]
        attack_types = [i for i in label_ids if i != b]
        aprecision, arecall, af1, _ = precision_recall_fscore_support(
            y, pred, labels=attack_types, average="macro", zero_division=0)
        healthy, attacks = y == b, y != b
        result.update(attack_type_macro_precision=float(aprecision), attack_type_macro_recall=float(arecall),
                      attack_type_macro_f1=float(af1),
                      attack_typing_accuracy=float(np.mean(pred[attacks] == y[attacks])) if attacks.any() else None,
                      benign_false_alarm_rate=float(np.mean(pred[healthy] != b)) if healthy.any() else None,
                      attack_detection_miss_rate=float(np.mean(pred[attacks] == b)) if attacks.any() else None)
    return result, per_class, cm
