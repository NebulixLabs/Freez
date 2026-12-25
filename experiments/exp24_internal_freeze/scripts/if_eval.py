"""Gate / metric / retrieval helpers for Exp24."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score


def bin_metrics(y_true, prob, thr=0.5):
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob, dtype=float)
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    tpr = tp / max(1, tp + fn); tnr = tn / max(1, tn + fp)
    acc = (tp + tn) / max(1, len(y))
    out = {'n': int(len(y)), 'n_unknown': int((y == 1).sum()), 'n_known': int((y == 0).sum()),
           'accuracy': round(float(acc), 4), 'balanced_accuracy': round(float((tpr + tnr) / 2), 4),
           'tpr_unknown_detected': round(float(tpr), 4), 'tnr_known_left_to_base': round(float(tnr), 4),
           'false_positive_rate_known': round(float(1 - tnr), 4),
           'false_negative_rate_unknown': round(float(1 - tpr), 4),
           'tp': tp, 'fn': fn, 'tn': tn, 'fp': fp}
    if len(np.unique(y)) > 1:
        out['auroc'] = round(float(roc_auc_score(y, p)), 4)
    else:
        out['auroc'] = None
    return out


def fit_eval_probe(X_cal, y_cal, X_test, y_test, seed=0, Cs=(0.01, 0.1, 1.0, 10.0)):
    """L2 logistic probe; choose C by 5-fold CV balanced accuracy on calibration only."""
    y_cal = np.asarray(y_cal).astype(int); y_test = np.asarray(y_test).astype(int)
    skf = StratifiedKFold(n_splits=min(5, int(min(y_cal.sum(), (1 - y_cal).sum()))), shuffle=True, random_state=seed)
    best = None; grid = {}
    for C in Cs:
        pipe = make_pipeline(StandardScaler(with_mean=False), LogisticRegression(C=C, max_iter=5000, solver='lbfgs'))
        try:
            sc = cross_val_score(pipe, X_cal, y_cal, cv=skf, scoring='balanced_accuracy').mean()
        except Exception:
            sc = 0.0
        grid[str(C)] = round(float(sc), 4)
        if best is None or sc > best[0] + 1e-9:
            best = (float(sc), C, pipe)
    cv_score, C, pipe = best
    pipe.fit(X_cal, y_cal)
    prob_test = pipe.predict_proba(X_test)[:, 1]
    metrics = bin_metrics(y_test, prob_test)
    metrics['cal_cv_balanced_accuracy'] = round(cv_score, 4)
    metrics['C'] = C
    metrics['cal_cv_grid'] = grid
    return prob_test, metrics


def paired_acc_contrast(correct_a, correct_b, n_boot=5000, seed=12345, label='A_minus_B'):
    a = np.asarray(correct_a).astype(float); b = np.asarray(correct_b).astype(float)
    diff = a - b; n = len(a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = diff[idx].mean(1)
    d_std = diff.std(ddof=1) / np.sqrt(n) if n > 1 else float('nan')
    return {'label': label, 'acc_diff_a_minus_b': round(float(diff.mean()), 4),
            'ci95': [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
            'p_le_0': round(float((boots <= 0).mean()), 5),
            'mcnemar_a_only': int(((a == 1) & (b == 0)).sum()),
            'mcnemar_b_only': int(((a == 0) & (b == 1)).sum()),
            'n': int(n)}


def acc_ci(correct, n_boot=3000, seed=12345):
    a = np.asarray(correct).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    boots = a[idx].mean(1)
    return {'n': int(len(a)), 'correct': int(a.sum()), 'accuracy': round(float(a.mean()), 4),
            'ci95': [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]}


def build_internal_vector_rag(query_emb, chunk_emb, chunk_texts, maxk=4, batch=256):
    """Return retrieved indices (N,maxk) and cosine sims using model's own embeddings."""
    sc = query_emb @ chunk_emb.T
    idx = np.argsort(-sc, axis=1)[:, :maxk]
    sims = np.take_along_axis(sc, idx, axis=1)
    return idx, sims
