"""Step: model. Trains on a join artifact's train table, predicts on its test table.

    input   a join artifact
    output  table `predictions`: p_id, date, y, y_prob, event, group
            `model.joblib`: the fitted model and its feature columns, so a chosen model
            can be used again without retraining (under data/, so never committed);
            a model with its own `save(fitted, dir)` writes its weights instead
            an embedding block wider than `EMBED_KEEP` is cut to `EMBED_DIMS` principal
            components fitted on the training rows; `tune=n` picks n settings from the model's SEARCH by
            3-fold cross-validation over the training patients, then refits on all of them

The identifier columns travel with the probabilities because the scoring needs them: an
event metric groups flagged days by `event`, and a per-group slice needs `group`.
`config.META_COLS` names every such column, and none of them is ever a feature.

Takes whatever dataset it is given, so smoothing and CPD can both be skipped entirely —
`join.run(artifacts=[])` is a raw-feature baseline and this step treats it like any
other input.

Depends on no other step: it only needs the two tables and a model name.
"""
from __future__ import annotations

import re

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from wearable import models, registry, store
from wearable.config import META_COLS, SEED

STEP = "model"
EMBED = re.compile(r"^(en_.+)_e\d+$")
# 512-1,536 raw embedding columns overfit ~250 positives; this many principal components
# reach the model instead. Not in config.py: `detect` hashes that whole file.
EMBED_DIMS = 16
# A block this narrow is read as it is: the TDA encoder's 44 numbers each mean something,
# and PCA keeps what varies most, not what predicts.
EMBED_KEEP = 64


def _xy(table: pd.DataFrame, feature_cols):
    X = table.reindex(columns=feature_cols).apply(pd.to_numeric, errors="coerce")
    y = table["y"].astype(int).to_numpy()
    return X, y


def _compress(Xtr, Xte, dims: int):
    """Each embedding block -> its first `dims` principal components, fitted on the
    training rows only. A row with a hole in the block stays blank."""
    blocks: dict[str, list[str]] = {}
    for c in Xtr.columns:
        if (m := EMBED.match(str(c))):
            blocks.setdefault(m.group(1), []).append(c)
    pcas = {}
    for pre, cols in blocks.items():
        if len(cols) <= max(dims, EMBED_KEEP):
            continue
        pca = pcas[pre] = PCA(dims, random_state=0).fit(Xtr.loc[Xtr[cols].notna().all(axis=1), cols])

        def reduce(X):
            ok = X[cols].notna().all(axis=1).to_numpy()
            z = np.full((len(X), dims), np.nan)
            z[ok] = pca.transform(X.loc[ok, cols])
            return X.drop(columns=cols).join(pd.DataFrame(z, index=X.index, columns=[f"{pre}_pc{i}" for i in range(dims)]))
        Xtr, Xte = reduce(Xtr), reduce(Xte)
    return Xtr, Xte, pcas


def _tune(mod, X, y, groups, n: int, seed: int) -> dict:
    """`n` settings drawn from the model's SEARCH, each scored by 3-fold cross-validation
    over the TRAINING patients (whole patients per fold); the best mean AUROC wins."""
    space = getattr(mod, "SEARCH", None)
    if not space:
        raise ValueError(f"{mod.__name__} has no SEARCH to tune over")
    rng, folds = np.random.default_rng(seed), list(GroupKFold(3).split(X, y, groups))
    best, best_auc = {}, -1.0
    for _ in range(n):
        cand = {k: v[rng.integers(len(v))] for k, v in space.items()}
        aucs = [roc_auc_score(y[te], mod.predict_proba(mod.fit(X.iloc[tr], y[tr], seed=seed, **cand), X.iloc[te]))
                for tr, te in folds if y[tr].any() and len(np.unique(y[te])) == 2]
        if aucs and np.mean(aucs) > best_auc:
            best, best_auc = cand, float(np.mean(aucs))
    return best


def run(join_artifact, model: str = models.DEFAULT_MODEL, seed: int = SEED,
        force: bool = False, **overrides):
    spec = registry.get("models", model)
    tune = int(overrides.pop("tune", 0))
    params = {**spec.params(**overrides), "seed": seed}
    if tune:
        params["tune"] = tune
    if "encode:" in join_artifact.method:      # it carries an embedding block
        params["embed_dims"] = EMBED_DIMS
    inputs = [join_artifact.ref]

    if not force:
        hit = store.find(STEP, model, params, inputs, spec.source_hash)
        if hit is not None:
            print(f"[model/{model}] reusing {hit.key[:12]}")
            return hit

    feature_cols = join_artifact.manifest.get("feature_cols") or []
    train = join_artifact.read_table("train")
    test = join_artifact.read_table("test")
    if not feature_cols:
        feature_cols = [c for c in train.columns if c not in META_COLS]

    Xtr, ytr = _xy(train, feature_cols)
    Xte, yte = _xy(test, feature_cols)
    Xtr, Xte, pcas = _compress(Xtr, Xte, EMBED_DIMS)
    if ytr.sum() == 0 or len(np.unique(ytr)) < 2:
        raise ValueError(f"train split has no positive class "
                         f"({ytr.sum()} positives of {len(ytr)}) — cannot fit")

    art = store.open_artifact(STEP, model, params, inputs, spec.source_hash,
                              label=spec.label)
    mod = spec.load()
    tuned = _tune(mod, Xtr, ytr, train["p_id"].to_numpy(), tune, seed) if tune else {}
    fitted = mod.fit(Xtr, ytr, seed=seed, **{**overrides, **tuned})
    prob = np.asarray(mod.predict_proba(fitted, Xte), dtype=float)

    carry = [c for c in META_COLS if c != "y" and c in test.columns]
    preds = test[carry].copy()
    preds["y"] = yte
    preds["y_prob"] = prob
    art.write_table("predictions", preds)
    if hasattr(mod, "save"):      # a model that cannot be pickled saves its own weights
        mod.save(fitted, art.dir)
    else:
        joblib.dump({"model": fitted, "features": feature_cols, "pca": pcas}, art.dir / "model.joblib")

    art.complete(n_train=len(Xtr), n_test=len(Xte), n_features=Xtr.shape[1],
                 train_positives=int(ytr.sum()), test_positives=int(yte.sum()),
                 mean_prob=float(prob.mean()), tuned=tuned)
    print(f"[model/{model}] fit on {len(Xtr):,} days, predicted {len(Xte):,} "
          f"(key {art.key[:12]})")
    return art
