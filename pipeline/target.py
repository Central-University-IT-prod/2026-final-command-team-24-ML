import logging

import pandas as pd

from ml_common import DATA_DIR, load_config, positive_reactions

logger = logging.getLogger(__name__)


def build_target() -> pd.DataFrame:
    views = pd.concat([
        pd.read_parquet(DATA_DIR / "views_part1.parquet"),
        pd.read_parquet(DATA_DIR / "views_part2.parquet"),
        pd.read_parquet(DATA_DIR / "views_part3.parquet"),
    ])

    views["event_dttm"] = pd.to_datetime(views["event_dttm"])
    views = views.sort_values("event_dttm").drop_duplicates(
        subset=["profile_id", "pulse_post_id"], keep="first"
    )

    dataset = views[["profile_id", "pulse_post_id", "event_dttm"]].copy()
    dataset["target"] = 0

    cfg = load_config()
    reactions = pd.read_parquet(DATA_DIR / "reaction.parquet")

    positive = set(positive_reactions(cfg))
    reactions["target"] = reactions["reaction_type_code"].apply(
        lambda x: 1 if x in positive else -1
    )
    reactions = reactions.sort_values("create_dttm").drop_duplicates(
        subset=["profile_id", "pulse_post_id"], keep="last"
    )

    reactions_slim = reactions[["profile_id", "pulse_post_id", "target"]].rename(
        columns={"target": "reaction_target"}
    )
    dataset = dataset.merge(reactions_slim, on=["profile_id", "pulse_post_id"], how="left")
    dataset["target"] = dataset["reaction_target"].fillna(dataset["target"]).astype(int)
    dataset = dataset.drop(columns=["reaction_target"])

    users_with_reactions = dataset[dataset["target"] != 0]["profile_id"].unique()
    dataset = dataset[dataset["profile_id"].isin(users_with_reactions)]

    RATIO = cfg["target"]["negative_sampling_ratio"]
    reacted = dataset[dataset["target"] != 0]
    zeros = dataset[dataset["target"] == 0]

    reaction_counts = reacted.groupby("profile_id").size().reset_index(name="n_reactions")
    zeros = zeros.merge(reaction_counts, on="profile_id", how="left")
    zeros["max_zeros"] = zeros["n_reactions"] * RATIO

    sampled_list = []
    for user_id, group in zeros.groupby("profile_id"):
        sample_size = min(len(group), int(group["max_zeros"].iloc[0]))
        sampled_list.append(group.sample(n=sample_size, random_state=42))
    sampled_zeros = pd.concat(sampled_list, ignore_index=True).drop(columns=["n_reactions", "max_zeros"])

    dataset = pd.concat([reacted, sampled_zeros], ignore_index=True)

    dataset["target"] = (dataset["target"] == 1).astype(int)

    pos = (dataset["target"] == 1).sum()
    neg = (dataset["target"] == 0).sum()
    logger.info(f"Target готов: {len(dataset):,} строк, pos={pos:,} ({pos/len(dataset):.1%}), neg={neg:,}")

    return dataset
