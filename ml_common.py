from pathlib import Path

import yaml

CONFIG_PATH = Path("config.yaml")
DATA_DIR = Path("casedata")
ARTIFACTS_DIR = Path("artifacts")
MODEL_PATH = ARTIFACTS_DIR / "ranker.cbm"
DATASET_FEATURES_PATH = ARTIFACTS_DIR / "dataset_features.parquet"
POST_VIEWS_PATH = ARTIFACTS_DIR / "post_views_count.parquet"

FEATURE_COLS = [
    "ticker_flg",
    "hashtag_flg",
    "strategy_flg",
    "image_flg",
    "author_type",
    "post_tag",
    "author_is_valuable",
    "post_likes_count",
    "post_views_count",
    "text_len",
    "n_tickers",
    "author_is_subscribed",
    "liked_author",
    "tag_overlap",
    "ticker_overlap",
]
CAT_FEATURES = ["author_type", "post_tag"]
DATASET_COLS = ["profile_id", "pulse_post_id", "event_dttm", "target", *FEATURE_COLS]


def load_config(path: Path = CONFIG_PATH) -> dict:
    with path.open() as f:
        return yaml.safe_load(f)


def positive_reactions(cfg: dict) -> tuple[str, ...]:
    return tuple(cfg["target"]["positive_reactions"])
