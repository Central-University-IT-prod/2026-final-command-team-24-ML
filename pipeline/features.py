import re
import logging

import numpy as np
import pandas as pd

from ml_common import (
    DATASET_COLS,
    DATASET_FEATURES_PATH,
    DATA_DIR,
    FEATURE_COLS,
    POST_VIEWS_PATH,
    load_config,
    positive_reactions,
)

logger = logging.getLogger(__name__)


def build_features(dataset: pd.DataFrame) -> pd.DataFrame:
    posts = pd.read_parquet(DATA_DIR / "posts.parquet")
    profiles = pd.read_parquet(DATA_DIR / "profiles.parquet")
    posts_tags = pd.read_parquet(DATA_DIR / "posts_tag.parquet")
    profiles_tags = pd.read_parquet(DATA_DIR / "profiles_tag.parquet")
    subscriptions = pd.read_parquet(DATA_DIR / "subscription.parquet")
    reactions = pd.read_parquet(DATA_DIR / "reaction.parquet")

    cfg = load_config()
    positive = set(positive_reactions(cfg))
    reactions["create_dttm"] = pd.to_datetime(reactions["create_dttm"])
    positive_rows = reactions[reactions["reaction_type_code"].isin(positive)].copy()

    def extract_tickers(text):
        if pd.isna(text):
            return set()
        return set(re.findall(r'\$([A-Za-z0-9]{1,10})', str(text)))

    posts["tickers"] = posts["post_txt"].apply(extract_tickers)
    post_tickers = dict(zip(posts["pulse_post_id"], posts["tickers"]))

    post_features = posts[["pulse_post_id", "profile_id", "ticker_flg", "hashtag_flg",
                            "strategy_flg", "image_flg"]].copy()
    post_features = post_features.rename(columns={"profile_id": "author_id"})

    post_features = post_features.merge(
        profiles[["profile_id", "profile_type_code"]].rename(
            columns={"profile_id": "author_id", "profile_type_code": "author_type"}
        ),
        on="author_id", how="left",
    )

    topic_tags_all = posts_tags[posts_tags["tag_category_code"] == "TOPIC"][
        ["pulse_post_id", "tag_type_code"]
    ]

    def pick_best_tag(group):
        tags = group["tag_type_code"].tolist()
        specific = [t for t in tags if t != "investments"]
        return specific[0] if specific else "investments"

    best_tags = (
        topic_tags_all.groupby("pulse_post_id")
        .apply(pick_best_tag, include_groups=False)
        .reset_index()
    )
    best_tags.columns = ["pulse_post_id", "post_tag"]

    post_features = post_features.merge(best_tags, on="pulse_post_id", how="left")
    post_features["post_tag"] = post_features["post_tag"].fillna("no_tag")

    valuable_authors = set(
        profiles_tags[profiles_tags["tag_type_code"] == "valuable"]["profile_id"]
    )
    post_features["author_is_valuable"] = post_features["author_id"].isin(valuable_authors).astype(int)

    post_likes = positive_rows.groupby("pulse_post_id").size()

    if not POST_VIEWS_PATH.exists():
        parts = sorted(DATA_DIR.glob("views_part*.parquet"))
        views_counts = pd.concat(
            pd.read_parquet(p, columns=["pulse_post_id"]) for p in parts
        ).groupby("pulse_post_id").size().reset_index(name="views_count")
        views_counts.to_parquet(POST_VIEWS_PATH, index=False)

    post_views = pd.read_parquet(POST_VIEWS_PATH).set_index("pulse_post_id")["views_count"]

    post_features["post_likes_total"] = post_features["pulse_post_id"].map(post_likes).fillna(0).astype(int)
    post_features["post_views_count"] = post_features["pulse_post_id"].map(post_views).fillna(0).astype(int)
    post_features["text_len"] = posts["post_txt"].fillna("").str.len()
    post_features["n_tickers"] = posts["tickers"].apply(len)

    dataset = dataset.merge(post_features, on="pulse_post_id", how="left")
    dataset = dataset.dropna(subset=["author_type"])
    users_own_reaction = (dataset["target"] == 1).astype(int)
    dataset["post_likes_count"] = dataset["post_likes_total"] - users_own_reaction
    dataset = dataset.drop(columns=["post_likes_total"])
    dataset["post_likes_count"] = np.log1p(dataset["post_likes_count"])
    dataset["post_views_count"] = np.log1p(dataset["post_views_count"])

    reactions_enriched = positive_rows[["profile_id", "pulse_post_id", "create_dttm"]].merge(
        posts[["pulse_post_id", "profile_id"]].rename(columns={"profile_id": "author_id"}),
        on="pulse_post_id", how="left",
    )
    reactions_enriched = reactions_enriched.merge(best_tags, on="pulse_post_id", how="left")
    reactions_enriched["post_tag"] = reactions_enriched["post_tag"].fillna("no_tag")
    reactions_enriched["tickers"] = reactions_enriched["pulse_post_id"].map(post_tickers)

    user_reaction_history = {}
    for user_id, group in reactions_enriched.groupby("profile_id"):
        group = group.sort_values("create_dttm")
        user_reaction_history[user_id] = list(zip(
            group["pulse_post_id"],
            group["author_id"],
            group["post_tag"],
            group["tickers"],
            group["create_dttm"],
        ))

    subscription_pairs = set(zip(subscriptions["subscriber_profile_id"], subscriptions["profile_id"]))
    dataset["author_is_subscribed"] = [
        1 if (user_id, author_id) in subscription_pairs else 0
        for user_id, author_id in zip(dataset["profile_id"], dataset["author_id"])
    ]

    def calc_temporal_features(user_id, author_id, current_post_id, current_tag, event_time):
        past_reactions = user_reaction_history.get(user_id, [])
        if not past_reactions:
            return 0, 0, 0

        current_post_tickers = post_tickers.get(current_post_id, set())
        liked_author = 0
        tag_overlap = 0
        ticker_overlap = 0

        for reaction_post_id, reaction_author_id, reaction_tag, reaction_tickers, reaction_time in past_reactions:
            if reaction_time >= event_time:
                break
            if reaction_post_id == current_post_id:
                continue
            if reaction_author_id == author_id:
                liked_author = 1
            if current_tag not in ("investments", "no_tag") and reaction_tag == current_tag:
                tag_overlap = 1
            if current_post_tickers and isinstance(reaction_tickers, set) and reaction_tickers & current_post_tickers:
                ticker_overlap = 1
            if liked_author and tag_overlap and ticker_overlap:
                break

        return liked_author, tag_overlap, ticker_overlap

    results = [
        calc_temporal_features(user_id, author_id, post_id, tag, event_time)
        for user_id, author_id, post_id, tag, event_time in zip(
            dataset["profile_id"],
            dataset["author_id"],
            dataset["pulse_post_id"],
            dataset["post_tag"],
            dataset["event_dttm"],
        )
    ]

    dataset["liked_author"] = [r[0] for r in results]
    dataset["tag_overlap"] = [r[1] for r in results]
    dataset["ticker_overlap"] = [r[2] for r in results]

    dataset[DATASET_COLS].to_parquet(DATASET_FEATURES_PATH, index=False)

    logger.info(f"Фичи готовы: {len(dataset):,} строк, {len(FEATURE_COLS)} фичей")

    return dataset
