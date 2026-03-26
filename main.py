import json
import re
import time
import logging
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from catboost import CatBoostClassifier

from ml_common import (
    ARTIFACTS_DIR,
    DATA_DIR,
    FEATURE_COLS,
    MODEL_PATH,
    POST_VIEWS_PATH,
    load_config,
    positive_reactions,
)

logger = logging.getLogger("ml-recommend")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


class Signals(BaseModel):
    likedTickers: list[str] = []
    likedTags: list[str] = []
    likedAuthorIds: list[str] = []
    likedContentIds: list[str] = []
    dislikedContentIds: list[str] = []
    subscribedAuthorIds: list[str] = []

class RecommendRequest(BaseModel):
    userId: str
    segment: str = ""
    postLimit: int = 5
    articleLimit: int = 2
    excludeContentIds: list[str] = []
    signals: Signals = Signals()

class RecommendItem(BaseModel):
    contentId: str
    reason: str
    confidence: float = 0.0

class RecommendResponse(BaseModel):
    mode: str
    posts: list[RecommendItem]
    articles: list[RecommendItem]

store = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    store["config"] = cfg

    model = CatBoostClassifier()
    model.load_model(str(MODEL_PATH))
    store["model"] = model

    if model.feature_names_ != FEATURE_COLS:
        raise RuntimeError(
            "Модель несовместима с текущей схемой фичей: "
            f"model={model.feature_names_} runtime={FEATURE_COLS}"
        )

    posts = pd.read_parquet(DATA_DIR / "posts_cleaned.parquet")
    profiles = pd.read_parquet(DATA_DIR / "profiles.parquet")
    posts_tags = pd.read_parquet(DATA_DIR / "posts_tag.parquet")
    profiles_tags = pd.read_parquet(DATA_DIR / "profiles_tag.parquet")
    reactions = pd.read_parquet(DATA_DIR / "reaction.parquet")

    positive = set(positive_reactions(cfg))
    positive_rows = reactions[reactions["reaction_type_code"].isin(positive)]

    posts["tickers"] = posts["post_txt"].fillna("").apply(
        lambda x: set(re.findall(r'\$([A-Za-z0-9]{1,10})', x))
    )

    post_df = posts[["pulse_post_id", "profile_id", "ticker_flg", "hashtag_flg",
                      "strategy_flg", "image_flg"]].copy()
    post_df = post_df.rename(columns={"profile_id": "author_id"})

    author_types = profiles.set_index("profile_id")["profile_type_code"].to_dict()
    post_df["author_type"] = post_df["author_id"].map(author_types).fillna("personal")

    topic_tags = posts_tags[posts_tags["tag_category_code"] == "TOPIC"]
    def pick_best_tag(group):
        tags = group["tag_type_code"].tolist()
        specific = [t for t in tags if t != "investments"]
        return specific[0] if specific else "investments"

    best_tags = topic_tags.groupby("pulse_post_id").apply(pick_best_tag, include_groups=False).to_dict()
    post_df["post_tag"] = post_df["pulse_post_id"].map(best_tags).fillna("no_tag")

    valuable = set(profiles_tags[profiles_tags["tag_type_code"] == "valuable"]["profile_id"])
    post_df["author_is_valuable"] = post_df["author_id"].isin(valuable).astype(int)

    post_likes = positive_rows.groupby("pulse_post_id").size()
    post_views = pd.read_parquet(POST_VIEWS_PATH).set_index("pulse_post_id")["views_count"]
    post_df["post_likes_count"] = np.log1p(post_df["pulse_post_id"].map(post_likes).fillna(0).astype(int))
    post_df["post_views_count"] = np.log1p(post_df["pulse_post_id"].map(post_views).fillna(0).astype(int))

    post_df["text_len"] = posts["post_txt"].fillna("").str.len().values

    post_df["n_tickers"] = posts["tickers"].apply(len).values

    post_df["tickers"] = posts["tickers"].values

    post_df["author_id_str"] = post_df["author_id"].astype(str)

    if "segments" not in posts.columns:
        post_df["segments"] = ""
    else:
        post_df["segments"] = posts["segments"].fillna("").values

    store["post_df"] = post_df

    store["metrics"] = {
        "total_requests": 0,
        "fallback_count": 0,
        "low_confidence_count": 0,
        "cold_start_count": 0,
        "total_latency_ms": 0.0,
        "total_avg_score": 0.0,
    }

    meta_path = ARTIFACTS_DIR / "model_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        store["model_meta"] = meta
        logger.info(
            f"Модель загружена: AUC={meta['test_auc']} data_hash={meta['data_hash']} "
            f"trained_at={meta['trained_at']} постов={len(post_df):,}"
        )
    else:
        logger.info(f"Модель загружена: постов={len(post_df):,} (meta отсутствует)")

    yield
    store.clear()


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    ok = "model" in store and "post_df" in store
    return {"status": "ok" if ok else "unavailable"}


@app.get("/metrics")
def metrics():
    m = store.get("metrics", {})
    total = m.get("total_requests", 0)
    return {
        "total_requests": total,
        "fallback_count": m.get("fallback_count", 0),
        "low_confidence_count": m.get("low_confidence_count", 0),
        "cold_start_count": m.get("cold_start_count", 0),
        "fallback_rate": round(m["fallback_count"] / total, 4) if total else 0,
        "low_confidence_rate": round(m["low_confidence_count"] / total, 4) if total else 0,
        "cold_start_rate": round(m["cold_start_count"] / total, 4) if total else 0,
        "avg_latency_ms": round(m["total_latency_ms"] / total, 1) if total else 0,
        "avg_model_score": round(m["total_avg_score"] / total, 4) if total else 0,
    }


def count_signals(signals: Signals) -> int:
    return sum([
        len(signals.likedTickers),
        len(signals.likedTags),
        len(signals.likedAuthorIds),
        len(signals.subscribedAuthorIds),
    ])


def build_features(candidates: pd.DataFrame, signals: Signals) -> pd.DataFrame:
    df = candidates.copy()

    subscribed = set(signals.subscribedAuthorIds)
    liked_authors = set(signals.likedAuthorIds)
    liked_tickers = set(signals.likedTickers)

    df["author_is_subscribed"] = df["author_id_str"].isin(subscribed).astype(int)
    df["liked_author"] = df["author_id_str"].isin(liked_authors).astype(int)

    valid_tags = set(signals.likedTags) - {"investments"}
    df["tag_overlap"] = df["post_tag"].isin(valid_tags).astype(int)

    if liked_tickers:
        tickers_arr = df["tickers"].values
        df["ticker_overlap"] = np.array(
            [1 if isinstance(t, set) and t & liked_tickers else 0 for t in tickers_arr],
            dtype=np.int8,
        )
        df["matched_tickers"] = [
            t & liked_tickers if isinstance(t, set) else set() for t in tickers_arr
        ]
    else:
        df["ticker_overlap"] = 0
        df["matched_tickers"] = [set()] * len(df)

    return df


def count_personalized_hits(df: pd.DataFrame) -> int:
    if df.empty:
        return 0

    personalized = (
        (df["author_is_subscribed"] == 1) |
        (df["liked_author"] == 1) |
        (df["tag_overlap"] == 1) |
        (df["ticker_overlap"] == 1)
    )
    return int(personalized.sum())


def detect_low_confidence(candidates: pd.DataFrame, n_signals: int, cfg: dict) -> dict:
    inspect_top_k = max(int(cfg["inspect_top_k"]), 2)

    raw_top_score = float(candidates["score_raw"].max()) if not candidates.empty else 0.0


    ranked = candidates.sort_values("score", ascending=False)
    top_slice = ranked.head(inspect_top_k)
    top_scores = top_slice["score"].tolist()
    top_gap = float(top_scores[0] - top_scores[-1]) if len(top_scores) > 1 else 0.0
    personalized_hits = count_personalized_hits(top_slice)

    reasons = []
    if n_signals < cfg["min_signals_for_personalization"]:
        reasons.append("cold_start")
    if raw_top_score < cfg["min_top_score"]:
        reasons.append("low_top_score")
    if len(top_scores) > 1 and top_gap < cfg["min_top_gap"]:
        reasons.append("ambiguous_top")
    if n_signals >= cfg["min_signals_for_personalization"] and personalized_hits == 0:
        reasons.append("no_personal_match")

    return {
        "is_low": bool(reasons),
        "reasons": reasons,
        "top_score": raw_top_score,
        "top_gap": top_gap,
        "personalized_hits": personalized_hits,
    }


def apply_safe_mode(candidates: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    popularity_raw = (
        cfg["popularity_likes_weight"] * candidates["post_likes_count"]
        + cfg["popularity_views_weight"] * candidates["post_views_count"]
    )
    candidates["popularity_rank"] = popularity_raw.rank(method="average", pct=True)
    candidates["model_rank"] = candidates["score_raw"].rank(method="average", pct=True)
    candidates["signal_bonus"] = (
        cfg["signal_liked_author"] * candidates["liked_author"]
        + cfg["signal_author_is_subscribed"] * candidates["author_is_subscribed"]
        + cfg["signal_ticker_overlap"] * candidates["ticker_overlap"]
        + cfg["signal_tag_overlap"] * candidates["tag_overlap"]
        + cfg["signal_author_is_valuable"] * candidates["author_is_valuable"]
    )
    candidates["final_score"] = (
        (cfg["popularity_weight"] * candidates["popularity_rank"]) +
        (cfg["signal_weight"] * candidates["signal_bonus"]) +
        (cfg["model_weight"] * candidates["model_rank"])
    )
    return candidates


def explain_reason(row: pd.Series) -> str:
    if row.get("author_is_subscribed") == 1:
        return "От автора, на которого вы подписаны"
    if row.get("liked_author") == 1:
        return "От автора, которого вы лайкали"
    if row.get("ticker_overlap") == 1:
        matched = row.get("matched_tickers", set())
        if matched:
            ticker_str = ", ".join(f"${t}" for t in list(matched)[:3])
            return f"Пост с тикером {ticker_str}"
    if row.get("tag_overlap") == 1:
        return f"Тема {row.get('post_tag', '')}, которая вам нравится"
    if row.get("post_likes_count", 0) > np.log1p(10):
        return "Популярный пост"
    if row.get("author_is_valuable") == 1:
        return "От качественного автора"
    return "Рекомендовано для вас"


def apply_diversity(df: pd.DataFrame, limit: int) -> pd.DataFrame:
    if limit <= 0:
        return pd.DataFrame()

    div = store["config"]["diversity"]
    max_tag = div["max_same_tag"]
    max_author = div["max_same_author"]
    max_ticker = div["max_same_ticker"]

    selected_indices = []
    tag_counts: dict[str, int] = {}
    author_counts: dict[str, int] = {}
    ticker_counts: dict[str, int] = {}

    for row in df.itertuples():
        tag = row.post_tag
        author = str(row.author_id)

        if tag_counts.get(tag, 0) >= max_tag:
            continue
        if author_counts.get(author, 0) >= max_author:
            continue

        post_tickers = row.tickers if isinstance(row.tickers, set) else set()
        if any(ticker_counts.get(t, 0) >= max_ticker for t in post_tickers):
            continue

        selected_indices.append(row.Index)
        tag_counts[tag] = tag_counts.get(tag, 0) + 1
        author_counts[author] = author_counts.get(author, 0) + 1
        for t in post_tickers:
            ticker_counts[t] = ticker_counts.get(t, 0) + 1

        if len(selected_indices) >= limit:
            break

    return df.loc[selected_indices] if selected_indices else pd.DataFrame()


def build_recommend_items(selected: pd.DataFrame) -> list[RecommendItem]:
    if selected.empty:
        return []

    items = []
    for _, row in selected.iterrows():
        items.append(RecommendItem(
            contentId=row["pulse_post_id"],
            reason=explain_reason(row),
            confidence=round(float(row["score_raw"]), 3),
        ))

    return items


def fallback_recommend(post_df: pd.DataFrame, request: RecommendRequest) -> RecommendResponse:
    exclude = set(request.excludeContentIds) | set(request.signals.dislikedContentIds)
    candidates = post_df[~post_df["pulse_post_id"].isin(exclude)]

    if request.segment:
        candidates = candidates[candidates["segments"].str.contains(request.segment, na=False)]

    candidates = candidates.sort_values("post_likes_count", ascending=False)

    posts_p = candidates[candidates["author_type"] == "personal"]
    articles = candidates[candidates["author_type"] == "business"]

    return RecommendResponse(
        mode="fallback",
        posts=[
            RecommendItem(contentId=pid, reason="Популярный пост")
            for pid in posts_p["pulse_post_id"].head(request.postLimit)
        ],
        articles=[
            RecommendItem(contentId=pid, reason="Популярная статья")
            for pid in articles["pulse_post_id"].head(request.articleLimit)
        ],
    )


@app.post("/recommend", response_model=RecommendResponse)
def recommend(request: RecommendRequest):
    model = store["model"]
    post_df = store["post_df"]
    start_time = time.time()

    try:
        exclude = set(request.excludeContentIds) | set(request.signals.dislikedContentIds)
        candidates = post_df[~post_df["pulse_post_id"].isin(exclude)]

        if request.segment:
            candidates = candidates[candidates["segments"].str.contains(request.segment, na=False)]

        candidates = build_features(candidates, request.signals)
        n_signals = count_signals(request.signals)

        proba = model.predict_proba(candidates[FEATURE_COLS])[:, 1]
        candidates["score_raw"] = proba
        candidates["score"] = proba
        avg_score_raw = float(proba.mean())

        boost_cfg = store["config"]["boost"]
        boost = np.ones(len(candidates))
        boost[candidates["liked_author"] == 1] *= boost_cfg["liked_author"]
        boost[candidates["tag_overlap"] == 1] *= boost_cfg["tag_overlap"]
        boost[candidates["author_is_subscribed"] == 1] *= boost_cfg["author_is_subscribed"]
        boost[candidates["ticker_overlap"] == 1] *= boost_cfg["ticker_overlap"]
        candidates["score"] = candidates["score"] * boost
        n_boosted = int((boost > 1).sum())

        conf = detect_low_confidence(candidates, n_signals, store["config"]["uncertainty"])
        mode = "personalized"

        if conf["is_low"]:
            mode = "hybrid_safe"
            candidates = apply_safe_mode(candidates, store["config"]["safe_mode"])
        else:
            candidates["final_score"] = candidates["score"]

        posts_df = candidates[candidates["author_type"] == "personal"].sort_values("final_score", ascending=False)
        articles_df = candidates[candidates["author_type"] == "business"].sort_values("final_score", ascending=False)

        posts_selected = apply_diversity(posts_df, request.postLimit)
        articles_selected = apply_diversity(articles_df, request.articleLimit)

        post_ids = build_recommend_items(posts_selected)
        article_ids = build_recommend_items(articles_selected)
        elapsed_ms = (time.time() - start_time) * 1000

        m = store["metrics"]
        m["total_requests"] += 1
        m["total_latency_ms"] += elapsed_ms
        m["total_avg_score"] += avg_score_raw
        if conf["is_low"]:
            m["low_confidence_count"] += 1
        if "cold_start" in conf["reasons"]:
            m["cold_start_count"] += 1

        total = m["total_requests"]
        if total >= 10:
            if m["fallback_count"] / total > 0.1:
                logger.warning(f"fallback_rate={m['fallback_count'] / total:.2%} превышает порог 10%")
            if m["low_confidence_count"] / total > 0.5:
                logger.warning(f"low_confidence_rate={m['low_confidence_count'] / total:.2%} превышает порог 50%")
            if m["cold_start_count"] / total > 0.5:
                logger.warning(f"cold_start_rate={m['cold_start_count'] / total:.2%} превышает порог 50%")
            avg_score = m["total_avg_score"] / total
            if avg_score < 0.3:
                logger.warning(f"avg_model_score={avg_score:.3f} ниже порога 0.3 — возможен data drift")

        logger.info(
            f"user={request.userId} mode={mode} signals={n_signals} boosted={n_boosted} "
            f"avg_score={avg_score_raw:.3f} top_score={conf['top_score']:.3f} top_gap={conf['top_gap']:.3f} "
            f"personalized_hits={conf['personalized_hits']} reasons={','.join(conf['reasons']) or '-'} "
            f"posts={len(post_ids)} articles={len(article_ids)} "
            f"time={elapsed_ms:.0f}ms"
        )

        return RecommendResponse(mode=mode, posts=post_ids, articles=article_ids)

    except Exception as e:
        elapsed_ms = (time.time() - start_time) * 1000
        m = store["metrics"]
        m["total_requests"] += 1
        m["fallback_count"] += 1
        m["total_latency_ms"] += elapsed_ms
        logger.error(f"user={request.userId} FALLBACK error={e} time={elapsed_ms:.0f}ms")
        return fallback_recommend(post_df, request)
