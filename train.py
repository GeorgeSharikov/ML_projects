import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from features import BASE_CATEGORICAL, BASE_NUMERIC, CORE_CATEGORICAL, CORE_NUMERIC
from features import build_features, group_ids


TARGET = "Transported"
SEED = 42
ENSEMBLE = {"CatBoost": 2, "CatBoost core": 1, "LightGBM": 1, "XGBoost": 1}


def baseline(model, numeric, categorical):
    preprocessor = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return make_pipeline(preprocessor, model)


def model_specs(raw_features, features, threads):
    categories = features.select_dtypes(include=["str", "object"]).columns.tolist()
    tree_features = features.copy()
    tree_features[categories] = tree_features[categories].astype("category")
    core_features = features[CORE_NUMERIC + CORE_CATEGORICAL]
    catboost = {
        "learning_rate": 0.035, "random_seed": SEED, "thread_count": threads,
        "allow_writing_files": False, "verbose": False,
    }

    return {
        "LogisticRegression": (
            baseline(LogisticRegression(C=0.5, max_iter=500), BASE_NUMERIC, BASE_CATEGORICAL),
            raw_features,
        ),
        "RandomForest": (
            baseline(RandomForestClassifier(n_estimators=400, min_samples_leaf=3,
                                            random_state=SEED, n_jobs=threads),
                     BASE_NUMERIC, BASE_CATEGORICAL),
            raw_features,
        ),
        "RandomForest engineered": (
            baseline(RandomForestClassifier(n_estimators=400, min_samples_leaf=3,
                                            random_state=SEED, n_jobs=threads),
                     CORE_NUMERIC, CORE_CATEGORICAL),
            core_features,
        ),
        "CatBoost": (
            CatBoostClassifier(iterations=850, depth=5, l2_leaf_reg=6,
                               cat_features=categories, **catboost),
            features,
        ),
        "CatBoost core": (
            CatBoostClassifier(iterations=1100, depth=6, l2_leaf_reg=5,
                               cat_features=CORE_CATEGORICAL, **catboost),
            core_features,
        ),
        "LightGBM": (
            LGBMClassifier(n_estimators=500, learning_rate=0.035, num_leaves=24, min_child_samples=36,
                           colsample_bytree=0.85, subsample=0.85, subsample_freq=1, reg_lambda=2,
                           random_state=SEED, n_jobs=threads, verbosity=-1),
            tree_features,
        ),
        "XGBoost": (
            XGBClassifier(n_estimators=550, learning_rate=0.03, max_depth=4,
                          min_child_weight=5, colsample_bytree=0.8, subsample=0.85, reg_lambda=2,
                          enable_categorical=True, tree_method="hist", random_state=SEED,
                          n_jobs=threads),
            tree_features,
        ),
    }


def validate(models, target, groups):
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
                 .split(np.zeros(len(target)), target, groups=groups))
    oof = pd.DataFrame(index=target.index, columns=models, dtype=float)
    for fold, (train, valid) in enumerate(folds, start=1):
        for name, (model, features) in models.items():
            model.fit(features.iloc[train], target.iloc[train])
            probabilities = model.predict_proba(features.iloc[valid])[:, 1]
            oof.loc[target.index[valid], name] = probabilities
            print(f"Fold {fold} · {name:23s} {accuracy_score(target.iloc[valid], probabilities >= 0.5):.5f}",
                  flush=True)
    return oof, folds


def ensemble(probabilities):
    return np.average(probabilities[list(ENSEMBLE)], axis=1, weights=list(ENSEMBLE.values()))


def summarize(oof, target, folds):
    results = {}
    for name in oof:
        prediction = oof[name].ge(0.5)
        scores = [accuracy_score(target.iloc[valid], prediction.iloc[valid]) for _, valid in folds]
        results[name] = {
            "oof_accuracy": accuracy_score(target, prediction),
            "fold_accuracy": scores,
            "fold_mean": float(np.mean(scores)),
            "fold_std": float(np.std(scores)),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description="Train and validate the Spaceship Titanic models.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    train = pd.read_csv(args.data_dir / "train.csv")
    test = pd.read_csv(args.data_dir / "test.csv")
    template = pd.read_csv(args.data_dir / "sample_submission.csv")
    manifest = pd.concat([train.drop(columns=TARGET), test], ignore_index=True)
    target = train[TARGET].astype(int)
    raw_features = manifest[BASE_NUMERIC + BASE_CATEGORICAL].copy()
    for column in BASE_CATEGORICAL:
        raw_features[column] = raw_features[column].astype("str").fillna("Unknown")
    features = build_features(manifest)
    models = model_specs(raw_features, features, args.threads)

    oof, folds = validate(models, target, group_ids(train))
    oof["Ensemble"] = ensemble(oof)
    metrics = summarize(oof, target, folds)
    print(pd.DataFrame(metrics).T[["oof_accuracy", "fold_mean", "fold_std"]].to_string(), flush=True)

    test_probabilities = pd.DataFrame(index=test.index)
    for name in ENSEMBLE:
        print(f"Refitting {name} on all {len(train)} labeled rows", flush=True)
        model, matrix = models[name]
        model.fit(matrix.iloc[:len(train)], target)
        test_probabilities[name] = model.predict_proba(matrix.iloc[len(train):])[:, 1]
    prediction = pd.Series(ensemble(test_probabilities) >= 0.5, index=test["PassengerId"])
    submission = template[["PassengerId"]].copy()
    submission[TARGET] = submission["PassengerId"].map(prediction)
    if not prediction.index.is_unique or len(submission) != len(test) or submission[TARGET].isna().any():
        raise ValueError("test.csv and sample_submission.csv must contain the same unique PassengerId values.")
    if not submission["PassengerId"].is_unique:
        raise ValueError("sample_submission.csv contains duplicate PassengerId values.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output_dir / "submission.csv", index=False)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Saved {len(submission)} predictions to {args.output_dir / 'submission.csv'}", flush=True)


if __name__ == "__main__":
    main()
