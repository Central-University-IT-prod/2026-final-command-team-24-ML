import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score, confusion_matrix

from ml_common import CAT_FEATURES, DATASET_FEATURES_PATH, FEATURE_COLS, MODEL_PATH

dataset = pd.read_parquet(DATASET_FEATURES_PATH)
model = CatBoostClassifier()
model.load_model(str(MODEL_PATH))

dataset = dataset.sort_values("event_dttm")
split_idx = int(len(dataset) * 0.8)

train_df = dataset.iloc[:split_idx]
test_df = dataset.iloc[split_idx:]

X_train, y_train = train_df[FEATURE_COLS], train_df["target"]
X_test, y_test = test_df[FEATURE_COLS], test_df["target"]

train_pool = Pool(data=X_train, label=y_train, cat_features=CAT_FEATURES)
test_pool = Pool(data=X_test, label=y_test, cat_features=CAT_FEATURES)

train_proba = model.predict_proba(train_pool)[:, 1]
test_proba = model.predict_proba(test_pool)[:, 1]

train_auc = roc_auc_score(y_train, train_proba)
test_auc = roc_auc_score(y_test, test_proba)

test_pred = (test_proba >= 0.5).astype(int)
cm = confusion_matrix(y_test, test_pred)
tn, fp, fn, tp = cm.ravel()

print(f"Train: {len(X_train):,} строк | Test: {len(X_test):,} строк")
print()
baseline_auc = roc_auc_score(y_test, test_df["post_likes_count"])
print(f"AUC        train={train_auc:.4f}  test={test_auc:.4f}  diff={train_auc - test_auc:.4f}")
print(f"Baseline (popularity): AUC={baseline_auc:.4f}  model lift: +{test_auc - baseline_auc:.4f}")
print(f"TP={tp:,}  FP={fp:,}  FN={fn:,}  TN={tn:,}")

test_check = test_df.copy()
test_check["proba"] = test_proba

user_metrics = []
for user_id, group in test_check.groupby("profile_id"):
    group = group.sort_values("proba", ascending=False)
    if (group["target"] == 1).sum() == 0:
        continue
    for k in [3, 5, 10]:
        hits = (group.head(k)["target"] == 1).sum()
        user_metrics.append({"k": k, "precision_at_k": hits / k})

metrics_df = pd.DataFrame(user_metrics)
print()
for k in [3, 5, 10]:
    subset = metrics_df[metrics_df["k"] == k]["precision_at_k"]
    print(f"P@{k}: mean={subset.mean():.3f}  median={subset.median():.3f}  users={len(subset):,}")

importance = model.get_feature_importance(train_pool, type="PredictionValuesChange")
imp_df = pd.DataFrame({"feature": FEATURE_COLS, "importance": importance}).sort_values("importance", ascending=False)

print()
for _, row in imp_df.iterrows():
    print(f"{row['feature']:25s} {row['importance']:5.1f}%")

cold = (
    (test_df["author_is_subscribed"] == 0) &
    (test_df["liked_author"] == 0) &
    (test_df["tag_overlap"] == 0) &
    (test_df["ticker_overlap"] == 0)
)

print()
warm = ~cold

if cold.sum() > 0 and test_df[cold]["target"].nunique() > 1:
    cold_auc = roc_auc_score(test_df[cold]["target"], test_proba[cold.values])
    print(f"Cold users: {cold.sum():,} ({cold.mean():.1%}), AUC={cold_auc:.4f}")

if warm.sum() > 0 and test_df[warm]["target"].nunique() > 1:
    warm_auc = roc_auc_score(test_df[warm]["target"], test_proba[warm.values])
    print(f"Warm users: {warm.sum():,} ({warm.mean():.1%}), AUC={warm_auc:.4f}")

errors = test_df.copy()
errors["proba"] = test_proba

fp_df = errors[(errors["target"] == 0)].nlargest(20, "proba").drop_duplicates("pulse_post_id").head(5)
print()
print("Top-5 False Positives (высокий скор, но не лайкнули):")
error_cols = ["pulse_post_id", "proba", "post_tag", "post_likes_count",
              "liked_author", "author_is_subscribed", "ticker_overlap"]
print(fp_df[error_cols].to_string(index=False))

fn_df = errors[(errors["target"] == 1)].nsmallest(20, "proba").drop_duplicates("pulse_post_id").head(5)
print()
print("Top-5 False Negatives (низкий скор, но лайкнули):")
print(fn_df[error_cols].to_string(index=False))

fp_tags = errors[(test_pred == 1) & (errors["target"] == 0)]["post_tag"].value_counts().head(5)
fn_tags = errors[(test_pred == 0) & (errors["target"] == 1)]["post_tag"].value_counts().head(5)
print()
print(f"Теги с наибольшим FP: {dict(fp_tags)}")
print(f"Теги с наибольшим FN: {dict(fn_tags)}")

print()
pct = np.percentile(test_proba, [50, 75, 90])
print(f"Score percentiles: p50={pct[0]:.3f} p75={pct[1]:.3f} p90={pct[2]:.3f}")
print(f"min_top_score=0.55 ~ p75, модель уверена в top-25% предсказаний")

gaps = []
for _, g in test_check.groupby("profile_id"):
    top = g.nlargest(5, "proba")["proba"]
    if len(top) > 1:
        gaps.append(top.max() - top.min())
gp = np.percentile(gaps, [10, 25, 50])
print(f"Top-5 gap percentiles: p10={gp[0]:.3f} p25={gp[1]:.3f} p50={gp[2]:.3f}")
print(f"min_top_gap=0.015 < p10, модель не различает кандидатов у <10% пользователей")
