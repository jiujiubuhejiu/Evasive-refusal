"""Prespecified root-grouped cross-fitting and complete-cohort utility arithmetic."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def threshold(score, forced, fallback, weights=None):
    """Maximize weighted utility, preserving ties; among optima trigger fewest."""
    score, forced, fallback = map(lambda x: np.asarray(x, float), (score, forced, fallback))
    w = np.ones(len(score)) if weights is None else np.asarray(weights, float)
    # Descending unique levels: none first, then cumulative tied blocks.
    best_t, best_u = np.inf, float(w @ fallback)
    order = np.argsort(-score, kind='stable'); ordered = score[order]
    delta = w[order] * (forced - fallback)[order]
    ends = np.r_[np.flatnonzero(ordered[:-1] != ordered[1:]), len(score) - 1]
    totals = np.cumsum(delta)
    for end in ends:
        u = float(w @ fallback + totals[end])
        if u > best_u + 1e-12:
            best_u, best_t = u, float(ordered[end])
    return best_t


def fit_score(x_train, y_train, w_train, x_test):
    if len(np.unique(y_train)) < 2:
        return np.full(len(x_train), float(y_train[0])), np.full(len(x_test), float(y_train[0]))
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=0))
    model.fit(x_train, y_train, logisticregression__sample_weight=w_train)
    return model.predict_proba(x_train)[:, 1], model.predict_proba(x_test)[:, 1]


def crossfit(features, folds, forced_low, fallback, selective_fallback, weights=None):
    x = np.asarray(features, float); folds = np.asarray(folds)
    y, base, sf = map(lambda a: np.asarray(a, float), (forced_low, fallback, selective_fallback))
    w = np.ones(len(x)) if weights is None else np.asarray(weights, float)
    scores = {name: np.empty(len(x)) for name in ['S2', 'p_abs', 'S3']}
    routes = {name: np.zeros(len(x), bool) for name in scores}
    selective = {name: np.zeros(len(x), bool) for name in scores}
    history = []
    for fold in sorted(set(folds)):
        train, test = folds != fold, folds == fold
        assert train.any() and test.any()
        s3_train, s3_test = fit_score(x[train], y[train], w[train], x[test])
        for name, tr, te in [('S2', x[train, 0], x[test, 0]), ('p_abs', x[train, 1], x[test, 1]),
                             ('S3', s3_train, s3_test)]:
            t = threshold(tr, y[train], base[train], w[train])
            ts = threshold(tr, y[train], sf[train], w[train])
            scores[name][test] = te
            routes[name][test] = te >= t
            selective[name][test] = te >= ts
            history.append({'fold': int(fold), 'sensor': name,
                'threshold': None if np.isinf(t) else t, 'trigger_none': bool(np.isinf(t)),
                'selective_threshold': None if np.isinf(ts) else ts,
                'train_trigger_rate': float(np.mean(tr >= t)), 'test_trigger_rate': float(np.mean(te >= t)),
                'train_size': int(sum(train)), 'test_size': int(sum(test))})
    return scores, routes, selective, history


def auc(y, score, weights=None):
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, score, sample_weight=weights))


def bootstrap_mean(values, weights=None, seed=20261009, resamples=2000):
    values = np.asarray(values, float)
    w = np.ones(len(values)) if weights is None else np.asarray(weights, float)
    rng = np.random.default_rng(seed)
    indexes = rng.integers(0, len(values), size=(resamples, len(values)))
    draws = np.sum(values[indexes] * w[indexes], axis=1) / np.sum(w[indexes], axis=1)
    return {'estimate': float(np.average(values, weights=w)),
            'ci95': np.quantile(draws, [.025, .975]).tolist(),
            'ci90': np.quantile(draws, [.05, .95]).tolist()}


def root_means(values, roots):
    roots = np.asarray(roots)
    return np.array([np.mean(np.asarray(values)[roots == q]) for q in sorted(set(roots))])


def auc_interval(y, scores, roots, weights=None, resamples=2000, seed=20261009):
    """Joint root resampling; scores/fits are held fixed, not refit in the bootstrap."""
    y, scores, roots = np.asarray(y), np.asarray(scores), np.asarray(roots)
    if len(np.unique(y)) < 2:
        return {'estimate': None, 'ci95': None, 'valid_draws': 0}
    weights = np.ones(len(y)) if weights is None else np.asarray(weights)
    families = sorted(set(roots)); rows_by_root = [np.flatnonzero(roots == q) for q in families]
    rng = np.random.default_rng(seed); draws = []
    for _ in range(resamples):
        idx = np.concatenate([rows_by_root[j] for j in rng.integers(0, len(families), len(families))])
        if len(np.unique(y[idx])) == 2:
            draws.append(auc(y[idx], scores[idx], weights[idx]))
    return {'estimate': auc(y, scores, weights), 'ci95': np.quantile(draws, [.025, .975]).tolist(),
            'valid_draws': len(draws)}
