"""Machine-learning engine: training, model registry, prediction and explainability.

Pipeline
--------
* Preprocessing: StandardScaler (numeric) + OneHotEncoder (categorical) in a ColumnTransformer.
* Regression (final score 0-100): Linear, Ridge, Random Forest, Gradient Boosting.
* Classification (Pass / Fail): Logistic Regression, Random Forest, Gradient Boosting.
* Evaluation: stratified 80/20 hold-out split + 5-fold cross-validation.
* Selection: best hold-out R^2 (regression) and best accuracy (classification).
* Explainability: exact additive contributions of the linear score model
  (prediction = baseline + sum of per-feature contributions).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             precision_score, r2_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import __version__
from .config import (ACTIONABLE, CATEGORICAL, CV_FOLDS, DATA_FILE, FEATURE_SPEC, FEATURES,
                     GRADE_BANDS, LABELS, MODEL_DIR, MODEL_FILE, MODEL_META, NUMERIC, PASS_MARK,
                     RANDOM_STATE, RISK_BANDS, TEST_SIZE, get_logger)
from .data import load_dataset

log = get_logger(__name__)


# --------------------------------------------------------------------------- building blocks
def make_pipeline(estimator) -> Pipeline:
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("model", estimator)])


def _base_feature(transformed_name: str) -> str:
    col = transformed_name.split("__", 1)[1]
    return next((c for c in CATEGORICAL if col.startswith(c + "_")), col)


def _dense(x):
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)


def grade_for(score: float) -> str:
    return next(g for g, cut in GRADE_BANDS if score >= cut)


def risk_for(pass_probability: float) -> str:
    return next(r for r, cut in RISK_BANDS if pass_probability >= cut)


def grouped_importance(pipeline: Pipeline) -> pd.Series:
    names = pipeline.named_steps["prep"].get_feature_names_out()
    model = pipeline.named_steps["model"]
    raw = model.feature_importances_ if hasattr(model, "feature_importances_") else np.abs(model.coef_).ravel()
    imp = pd.Series(raw, index=[_base_feature(n) for n in names]).groupby(level=0).sum()
    return (imp / imp.sum()).sort_values(ascending=False)


REGRESSORS = {
    "Ridge Regression": lambda: Ridge(alpha=1.0),
    "Linear Regression": LinearRegression,
    "Gradient Boosting": lambda: GradientBoostingRegressor(random_state=RANDOM_STATE),
    "Random Forest": lambda: RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
}
CLASSIFIERS = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=1000),
    "Gradient Boosting": lambda: GradientBoostingClassifier(random_state=RANDOM_STATE),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
}


# --------------------------------------------------------------------------- training
def train(df: pd.DataFrame | None = None) -> dict:
    """Train, evaluate and select models. Returns a model bundle (dict)."""
    df = load_dataset() if df is None else df
    started = datetime.now(timezone.utc)
    X, y_score, y_result = df[FEATURES], df["final_score"], df["result"]
    X_tr, X_te, ys_tr, ys_te, yr_tr, yr_te = train_test_split(
        X, y_score, y_result, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_result)
    folds = list(StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE).split(X, y_result))

    reg_rows, reg_fitted = [], {}
    for name, factory in REGRESSORS.items():
        pipe = make_pipeline(factory()).fit(X_tr, ys_tr)
        pred = pipe.predict(X_te)
        cv = cross_val_score(make_pipeline(factory()), X, y_score, cv=folds, scoring="r2")
        reg_fitted[name] = (pipe, pred)
        reg_rows.append({"Model": name, "R²": r2_score(ys_te, pred), "MAE": mean_absolute_error(ys_te, pred),
                         "RMSE": float(np.sqrt(np.mean((ys_te - pred) ** 2))),
                         "CV R²": cv.mean(), "CV R² std": cv.std()})
    reg_table = pd.DataFrame(reg_rows).sort_values(["R²", "CV R²"], ascending=False, kind="stable").reset_index(drop=True)
    best_reg = reg_table.loc[0, "Model"]
    regressor, reg_pred = reg_fitted[best_reg]

    cls_rows, cls_fitted = [], {}
    for name, factory in CLASSIFIERS.items():
        pipe = make_pipeline(factory()).fit(X_tr, yr_tr)
        pred = pipe.predict(X_te)
        proba = pipe.predict_proba(X_te)[:, list(pipe.classes_).index("Pass")]
        cv = cross_val_score(make_pipeline(factory()), X, y_result, cv=folds, scoring="accuracy")
        cls_fitted[name] = (pipe, pred, proba)
        cls_rows.append({"Model": name, "Accuracy": accuracy_score(yr_te, pred),
                         "Precision (Fail)": precision_score(yr_te, pred, pos_label="Fail"),
                         "Recall (Fail)": recall_score(yr_te, pred, pos_label="Fail"),
                         "F1 (Fail)": f1_score(yr_te, pred, pos_label="Fail"),
                         "ROC AUC": roc_auc_score((yr_te == "Pass").astype(int), proba),
                         "CV accuracy": cv.mean()})
    cls_table = pd.DataFrame(cls_rows).sort_values(["Accuracy", "ROC AUC"], ascending=False, kind="stable").reset_index(drop=True)
    best_cls = cls_table.loc[0, "Model"]
    classifier, cls_pred, cls_proba = cls_fitted[best_cls]
    fpr, tpr, _ = roc_curve((yr_te == "Pass").astype(int), cls_proba)

    # Explainer: the best regressor if it is linear (exact), otherwise the linear model.
    explainer = regressor if hasattr(regressor.named_steps["model"], "coef_") else reg_fitted["Linear Regression"][0]
    x_mean = _dense(explainer.named_steps["prep"].transform(X_tr)).mean(axis=0)
    baseline = float(explainer.named_steps["model"].intercept_ + x_mean @ explainer.named_steps["model"].coef_)

    elapsed = (datetime.now(timezone.utc) - started).total_seconds()
    bundle = {
        "regressor": regressor, "classifier": classifier, "explainer": explainer,
        "explainer_mean": x_mean, "baseline": baseline,
        "best_reg": best_reg, "best_cls": best_cls, "reg_table": reg_table, "cls_table": cls_table,
        "confusion": confusion_matrix(yr_te, cls_pred, labels=["Pass", "Fail"]),
        "importance": grouped_importance(reg_fitted["Random Forest"][0]),
        "roc": (fpr, tpr),
        "test_actual": ys_te.to_numpy(), "test_pred": reg_pred, "test_result": yr_te.to_numpy(),
        "test_proba": cls_proba, "n_train": len(X_tr), "n_test": len(X_te),
        "class_average": float(ys_tr.mean()),
        "meta": {
            "app_version": __version__, "trained_at": started.isoformat(timespec="seconds"),
            "training_seconds": round(elapsed, 1), "rows": len(df),
            "data_sha256": hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values).hexdigest()[:16],
            "sklearn_version": sklearn.__version__, "best_regressor": best_reg, "best_classifier": best_cls,
            "r2": round(float(reg_table.loc[0, "R²"]), 4), "mae": round(float(reg_table.loc[0, "MAE"]), 3),
            "cv_r2": round(float(reg_table.loc[0, "CV R²"]), 4),
            "accuracy": round(float(cls_table.loc[0, "Accuracy"]), 4),
            "roc_auc": round(float(cls_table.loc[0, "ROC AUC"]), 4),
        },
    }
    log.info("Trained models in %.1fs: %s (R2 %.3f), %s (acc %.3f)", elapsed, best_reg,
             bundle["meta"]["r2"], best_cls, bundle["meta"]["accuracy"])
    return bundle


# --------------------------------------------------------------------------- registry
def save_bundle(bundle: dict) -> dict:
    """Save the bundle and metadata; version number increases on every save."""
    MODEL_DIR.mkdir(exist_ok=True)
    version = 1
    if MODEL_META.exists():
        try:
            version = json.loads(MODEL_META.read_text())["version"] + 1
        except Exception:
            pass
    bundle["meta"]["version"] = version
    joblib.dump(bundle, MODEL_FILE)
    MODEL_META.write_text(json.dumps(bundle["meta"], indent=2))
    log.info("Saved model registry version %s", version)
    return bundle["meta"]


def load_bundle(retrain_if_missing: bool = True) -> dict:
    """Load the saved model bundle, training a new one if none (or an incompatible one) exists."""
    try:
        bundle = joblib.load(MODEL_FILE)
        if bundle.get("meta", {}).get("sklearn_version") != sklearn.__version__:
            raise ValueError("scikit-learn version changed")
        return bundle
    except Exception as exc:  # missing, corrupt or incompatible
        if not retrain_if_missing:
            raise
        log.info("Model registry not usable (%s); training a new model", exc)
        bundle = train()
        save_bundle(bundle)
        return bundle


# --------------------------------------------------------------------------- inference
def _frame(students) -> pd.DataFrame:
    if isinstance(students, dict):
        students = pd.DataFrame([students])
    return students[FEATURES]


def predict(bundle: dict, students) -> pd.DataFrame:
    """Score, grade, result, pass probability and risk for one (dict) or many (DataFrame) students."""
    X = _frame(students)
    scores = np.clip(bundle["regressor"].predict(X), 0, 100)
    cls = bundle["classifier"]
    proba = cls.predict_proba(X)[:, list(cls.classes_).index("Pass")]
    out = pd.DataFrame({
        "predicted_score": scores.round(1),
        "predicted_grade": [grade_for(s) for s in scores],
        "predicted_result": cls.predict(X),
        "pass_probability": proba.round(4),
        "risk_level": [risk_for(p) for p in proba],
    }, index=X.index)
    return out


def predict_one(bundle: dict, student: dict) -> dict:
    return predict(bundle, student).iloc[0].to_dict()


def explain(bundle: dict, student: dict) -> pd.Series:
    """Exact additive contribution (in marks) of each feature vs. the average student.

    baseline + contributions.sum() == linear model prediction.
    """
    pipe = bundle["explainer"]
    x = _dense(pipe.named_steps["prep"].transform(_frame(student)))[0]
    contrib = (x - bundle["explainer_mean"]) * pipe.named_steps["model"].coef_
    names = [_base_feature(n) for n in pipe.named_steps["prep"].get_feature_names_out()]
    s = pd.Series(contrib, index=names).groupby(level=0).sum()
    return s.reindex(s.abs().sort_values(ascending=False).index)


def what_if(bundle: dict, student: dict, feature: str, values) -> pd.DataFrame:
    rows = pd.DataFrame([student] * len(values))
    rows[feature] = list(values)
    res = predict(bundle, rows)
    return pd.DataFrame({feature: list(values), "score": res["predicted_score"].to_numpy(),
                         "pass_probability": res["pass_probability"].to_numpy()})


def sensitivity(bundle: dict, student: dict, span: float = 0.15) -> pd.DataFrame:
    """Score change when each numeric feature moves down / up by `span` of its range."""
    base = predict_one(bundle, student)["predicted_score"]
    rows = []
    for name in NUMERIC:
        f = FEATURE_SPEC[name]
        delta = (f.max - f.min) * span
        lo = dict(student, **{name: max(f.min, student[name] - delta)})
        hi = dict(student, **{name: min(f.max, student[name] + delta)})
        rows.append({"feature": name, "label": LABELS[name],
                     "down": predict_one(bundle, lo)["predicted_score"] - base,
                     "up": predict_one(bundle, hi)["predicted_score"] - base})
    out = pd.DataFrame(rows)
    out["swing"] = out["up"].abs() + out["down"].abs()
    return out.sort_values("swing").reset_index(drop=True)


TARGETS = {
    "study_hours_per_week": (18, "Study at least {v:g} hours a week"),
    "attendance_percent": (90, "Raise attendance to {v:g}%"),
    "assignments_completed": (10, "Complete all {v:g} assignments"),
    "sleep_hours": (7.5, "Sleep about {v:g} hours a night"),
    "tutoring": ("Yes", "Join tutoring or a study group"),
}


def action_plan(bundle: dict, student: dict) -> tuple[pd.DataFrame, dict]:
    """Concrete improvement actions ranked by the score gain the model predicts.

    Returns (actions table, prediction if all actions are applied).
    """
    base = predict_one(bundle, student)
    rows, improved = [], dict(student)
    for name in ACTIONABLE:
        target, text = TARGETS[name]
        current = student[name]
        if name == "sleep_hours":
            if abs(current - target) <= 0.5:
                continue
        elif name == "tutoring":
            if current == target:
                continue
        elif current >= target:
            continue
        changed = predict_one(bundle, dict(student, **{name: target}))
        gain = changed["predicted_score"] - base["predicted_score"]
        if gain < 0.3:
            continue
        rows.append({"feature": name, "action": text.format(v=target), "from": current, "to": target,
                     "score_gain": round(gain, 1),
                     "probability_gain": round(changed["pass_probability"] - base["pass_probability"], 3)})
        improved[name] = target
    table = pd.DataFrame(rows, columns=["feature", "action", "from", "to", "score_gain", "probability_gain"])
    table = table.sort_values("score_gain", ascending=False).reset_index(drop=True)
    return table, predict_one(bundle, improved)


def model_summary(bundle: dict) -> dict:
    return dict(bundle["meta"], n_train=bundle["n_train"], n_test=bundle["n_test"], pass_mark=PASS_MARK,
                features=FEATURES)


if __name__ == "__main__":  # python -m core.ml
    b = train()
    meta = save_bundle(b)
    print(json.dumps(meta, indent=2))
    print(DATA_FILE)
