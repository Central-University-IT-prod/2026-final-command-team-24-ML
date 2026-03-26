import hashlib
import json
import logging
from datetime import datetime, timezone

import pandas as pd
from catboost import CatBoostClassifier, Pool

from ml_common import (
    ARTIFACTS_DIR,
    CAT_FEATURES,
    FEATURE_COLS,
    MODEL_PATH,
    load_config,
)

logger = logging.getLogger(__name__)


def train_model(dataset: pd.DataFrame) -> CatBoostClassifier:
    cfg = load_config()
    model_cfg = cfg["model"]

    dataset = dataset.sort_values("event_dttm")
    split_idx = int(len(dataset) * 0.8)

    train_df = dataset.iloc[:split_idx]
    test_df = dataset.iloc[split_idx:]

    X_train, y_train = train_df[FEATURE_COLS], train_df["target"]
    X_test, y_test = test_df[FEATURE_COLS], test_df["target"]

    train_pool = Pool(data=X_train, label=y_train, cat_features=CAT_FEATURES)
    test_pool = Pool(data=X_test, label=y_test, cat_features=CAT_FEATURES)

    model = CatBoostClassifier(
        iterations=model_cfg["iterations"],
        learning_rate=model_cfg["learning_rate"],
        depth=model_cfg["depth"],
        eval_metric=model_cfg["eval_metric"],
        random_seed=model_cfg["random_seed"],
        verbose=100,
        auto_class_weights=model_cfg["auto_class_weights"],
    )
    model.fit(train_pool, eval_set=test_pool, use_best_model=True)

    evals = model.get_evals_result()
    auc_values = evals["validation"]["AUC"]
    best_auc = max(auc_values)
    best_iter = auc_values.index(best_auc)

    test_proba = model.predict_proba(test_pool)[:, 1]
    avg_pos = test_proba[y_test == 1].mean()
    avg_neg = test_proba[y_test == 0].mean()

    logger.info(
        f"AUC={best_auc:.4f} (iter={best_iter}) "
        f"P(like|pos)={avg_pos:.3f} P(like|neg)={avg_neg:.3f}"
    )

    model.save_model(str(MODEL_PATH))

    data_hash = hashlib.md5(
        dataset[FEATURE_COLS].head(5000).to_csv().encode()
    ).hexdigest()[:12]

    meta = {
        "test_auc": round(best_auc, 4),
        "best_iteration": best_iter,
        "train_size": len(train_df),
        "test_size": len(test_df),
        "features": FEATURE_COLS,
        "config": model_cfg,
        "data_hash": data_hash,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_path = ARTIFACTS_DIR / "model_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    logger.info(f"Модель сохранена: {MODEL_PATH} (AUC={best_auc:.4f}, data_hash={data_hash})")

    return model
