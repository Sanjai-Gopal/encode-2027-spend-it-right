"""
Prepare anonymized, strictly-causal post-level features and creator/topic summaries
from the public Shofo TikTok dataset (Shofo/shofo-tiktok-general-small).
"""
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    CUTOFF_DATE,
    DATA_PROCESSED_DIR,
    POSTS_FEATURES_PATH,
    CREATORS_SUMMARY_PATH,
    TOPIC_TIMESERIES_PATH,
    RAW_PARQUET,
    TOPIC_KEYWORDS,
    TOPICS,
)


def anonymize_creator(handle: str) -> str:
    digest = hashlib.sha256(f"spend-it-right::{handle}".encode("utf-8")).hexdigest()[:8].upper()
    return f"CR-{digest}"


def parse_json_safe(val, default):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return default
    if isinstance(val, (dict, list)):
        return val
    try:
        return json.loads(val)
    except Exception:
        return default


def classify_topic(hashtags_list, description: str, transcript: str) -> str:
    text = " ".join([
        " ".join(str(h).lower().strip("#") for h in (hashtags_list or [])),
        str(description or "").lower(),
        str(transcript or "")[:300].lower(),
    ])
    tokens = set(re.findall(r"[a-z0-9_]+", text))
    best_topic = "Comedy & Entertainment"
    best_score = 0
    for topic, kws in TOPIC_KEYWORDS.items():
        score = sum(1 for kw in kws if kw in tokens or (len(kw) > 4 and kw in text))
        if score > best_score:
            best_score = score
            best_topic = topic
    return best_topic


def main():
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading {RAW_PARQUET}...")
    cols = [
        "video_id", "creator", "date_posted", "hashtags", "description",
        "transcript", "engagement_metrics", "language", "duration_ms",
        "is_ai_generated", "is_ad",
    ]
    df = pd.read_parquet(RAW_PARQUET, columns=cols)
    print(f"Raw rows: {len(df)}")

    df["dt"] = pd.to_datetime(df["date_posted"], errors="coerce", utc=True)
    df = df.dropna(subset=["dt", "creator"]).copy()

    # Parse engagement metrics
    metrics = df["engagement_metrics"].apply(lambda x: parse_json_safe(x, {}))
    df["views"] = metrics.apply(lambda m: int(m.get("play_count") or 0))
    df["likes"] = metrics.apply(lambda m: int(m.get("like_count") or 0))
    df["comments"] = metrics.apply(lambda m: int(m.get("comment_count") or 0))
    df["shares"] = metrics.apply(lambda m: int(m.get("share_count") or 0))
    df["saves"] = metrics.apply(lambda m: int(m.get("collect_count") or 0))

    # Filter out 0-view or invalid rows
    df = df[df["views"] >= 10].copy()
    df["log_views"] = np.log1p(df["views"])
    df["like_rate"] = df["likes"] / df["views"]
    df["comment_rate"] = df["comments"] / df["views"]
    df["share_rate"] = df["shares"] / df["views"]
    df["save_rate"] = df["saves"] / df["views"]
    df["engagement_rate"] = (df["likes"] + df["comments"] + df["shares"] + df["saves"]) / df["views"]

    # Anonymize creators
    df["creator_id"] = df["creator"].astype(str).apply(anonymize_creator)

    # Parse hashtags & classify topics
    hashtags_parsed = df["hashtags"].apply(lambda x: parse_json_safe(x, []))
    df["hashtag_count"] = hashtags_parsed.apply(len)
    df["desc_len"] = df["description"].fillna("").astype(str).str.len()
    df["has_transcript"] = (df["transcript"].fillna("").astype(str).str.len() > 20).astype(int)
    df["duration_sec"] = (df["duration_ms"].fillna(0).astype(float) / 1000.0).clip(1.0, 600.0)
    df["is_ad_int"] = df["is_ad"].fillna(False).astype(int)
    df["is_ai_int"] = df["is_ai_generated"].fillna(False).astype(int)
    df["hour_of_day"] = df["dt"].dt.hour
    df["day_of_week"] = df["dt"].dt.dayofweek

    lang_parsed = df["language"].apply(lambda x: parse_json_safe(x, {}))
    df["region"] = lang_parsed.apply(lambda l: str(l.get("region") or "US"))
    df["desc_lang"] = lang_parsed.apply(lambda l: str(l.get("desc_language") or "en"))

    print("Classifying topics...")
    df["topic"] = [
        classify_topic(h, d, t)
        for h, d, t in zip(hashtags_parsed, df["description"], df["transcript"])
    ]
    topic_to_idx = {t: i for i, t in enumerate(TOPICS)}
    df["topic_idx"] = df["topic"].map(topic_to_idx).fillna(0).astype(int)

    # Build monthly topic timeseries for Trend Scout
    df["year_month"] = df["dt"].dt.tz_localize(None).dt.to_period("M").astype(str)
    topic_ts = (
        df.groupby(["year_month", "topic"])
        .agg(
            post_count=("video_id", "count"),
            total_views=("views", "sum"),
            median_views=("views", "median"),
            mean_engagement=("engagement_rate", "mean"),
        )
        .reset_index()
        .sort_values(["topic", "year_month"])
    )
    topic_ts.to_parquet(TOPIC_TIMESERIES_PATH, index=False)
    print(f"Saved topic timeseries: {topic_ts.shape}")

    # Compute strictly-causal rolling topic growth (past 30d vs prior 30d) by day
    df["date_day"] = df["dt"].dt.floor("D")
    daily_topic = (
        df.groupby(["date_day", "topic"])
        .agg(day_views=("views", "sum"), day_posts=("video_id", "count"))
        .reset_index()
        .sort_values(["topic", "date_day"])
    )
    # Reindex daily to compute rolling 30d sums cleanly
    all_days = pd.date_range(daily_topic["date_day"].min(), daily_topic["date_day"].max(), freq="D", tz="UTC")
    growth_frames = []
    for topic in TOPICS:
        sub = daily_topic[daily_topic["topic"] == topic].set_index("date_day")[["day_views", "day_posts"]].reindex(all_days, fill_value=0)
        # Shift by 1 day so day t only sees strictly prior days (< t)
        views_30d = sub["day_views"].shift(1).rolling(30, min_periods=1).sum()
        views_prev30d = sub["day_views"].shift(31).rolling(30, min_periods=1).sum()
        growth = np.log1p(views_30d) - np.log1p(views_prev30d.fillna(0))
        gf = pd.DataFrame({
            "date_day": all_days,
            "topic": topic,
            "topic_30d_growth": growth.values,
            "topic_30d_posts": sub["day_posts"].shift(1).rolling(30, min_periods=1).sum().fillna(0).values,
        })
        growth_frames.append(gf)
    topic_growth_df = pd.concat(growth_frames, ignore_index=True)
    df = df.merge(topic_growth_df, on=["date_day", "topic"], how="left")

    # Sort by creator_id and dt for strictly causal rolling creator features
    df = df.sort_values(["creator_id", "dt"]).reset_index(drop=True)

    # Keep creators with at least 3 total posts so we have meaningful history
    creator_counts = df["creator_id"].value_counts()
    active_creators = creator_counts[creator_counts >= 3].index
    df = df[df["creator_id"].isin(active_creators)].copy().reset_index(drop=True)
    print(f"Filtered to creators with >=3 posts: {len(df)} posts across {df['creator_id'].nunique()} creators")

    # Compute strictly-causal per-creator history features
    g = df.groupby("creator_id", group_keys=False)

    df["prev_post_count"] = g.cumcount()
    # Shifted values so current post never leaks into its own features
    s_log_views = g["log_views"].shift(1)
    s_like_rate = g["like_rate"].shift(1)
    s_comment_rate = g["comment_rate"].shift(1)
    s_share_rate = g["share_rate"].shift(1)
    s_save_rate = g["save_rate"].shift(1)
    s_eng_rate = g["engagement_rate"].shift(1)
    s_dt = g["dt"].shift(1)

    df["prev_mean_log_views"] = s_log_views.groupby(df["creator_id"]).expanding().mean().reset_index(level=0, drop=True)
    df["prev_median_log_views"] = s_log_views.groupby(df["creator_id"]).expanding().median().reset_index(level=0, drop=True)
    df["prev_std_log_views"] = s_log_views.groupby(df["creator_id"]).expanding().std().reset_index(level=0, drop=True).fillna(0.5)
    df["prev_recent3_mean_log_views"] = s_log_views.groupby(df["creator_id"]).rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    df["prev_recent5_mean_log_views"] = s_log_views.groupby(df["creator_id"]).rolling(5, min_periods=1).mean().reset_index(level=0, drop=True)
    df["prev_momentum"] = (df["prev_recent3_mean_log_views"] - df["prev_mean_log_views"]).fillna(0.0)

    df["prev_mean_like_rate"] = s_like_rate.groupby(df["creator_id"]).expanding().mean().reset_index(level=0, drop=True)
    df["prev_mean_comment_rate"] = s_comment_rate.groupby(df["creator_id"]).expanding().mean().reset_index(level=0, drop=True)
    df["prev_mean_share_rate"] = s_share_rate.groupby(df["creator_id"]).expanding().mean().reset_index(level=0, drop=True)
    df["prev_mean_save_rate"] = s_save_rate.groupby(df["creator_id"]).expanding().mean().reset_index(level=0, drop=True)
    df["prev_mean_eng_rate"] = s_eng_rate.groupby(df["creator_id"]).expanding().mean().reset_index(level=0, drop=True)

    df["days_since_last_post"] = ((df["dt"] - s_dt).dt.total_seconds() / 86400.0).fillna(14.0).clip(0.01, 365.0)

    # Keep only rows with at least 2 prior posts for modeling
    model_df = df[df["prev_post_count"] >= 2].copy().reset_index(drop=True)
    keep_cols = [
        "video_id", "creator_id", "dt", "year_month", "topic", "topic_idx",
        "region", "desc_lang", "views", "log_views", "likes", "comments", "shares", "saves",
        "like_rate", "comment_rate", "share_rate", "save_rate", "engagement_rate",
        "duration_sec", "hashtag_count", "desc_len", "has_transcript",
        "is_ad_int", "is_ai_int", "hour_of_day", "day_of_week",
        "topic_30d_growth", "topic_30d_posts",
        "prev_post_count", "prev_mean_log_views", "prev_median_log_views",
        "prev_std_log_views", "prev_recent3_mean_log_views", "prev_recent5_mean_log_views",
        "prev_momentum", "prev_mean_like_rate", "prev_mean_comment_rate",
        "prev_mean_share_rate", "prev_mean_save_rate", "prev_mean_eng_rate",
        "days_since_last_post",
    ]
    model_df = model_df[keep_cols].copy()
    model_df.to_parquet(POSTS_FEATURES_PATH, index=False)
    print(f"Saved model-ready posts_features: {model_df.shape}")

    # Build creator summary as of CUTOFF_DATE (strictly pre-cutoff history!)
    cutoff_ts = pd.Timestamp(CUTOFF_DATE)
    pre_df = df[df["dt"] < cutoff_ts].copy()
    post_df = df[df["dt"] >= cutoff_ts].copy()

    def summarize_creator(grp: pd.DataFrame) -> pd.Series:
        grp = grp.sort_values("dt")
        recent3 = grp.tail(3)
        top_topic = grp["topic"].mode().iloc[0] if len(grp["topic"].mode()) > 0 else "Comedy & Entertainment"
        # Simulated cost per sponsored post in INR (explicitly labeled as simulated in UI/report)
        # Scales sub-linearly with median views: base ₹12,000 + 0.045 * (median_views ** 0.72)
        med_v = float(grp["views"].median())
        sim_price = int(round((12000 + 0.045 * (max(med_v, 100) ** 0.72)) / 1000.0) * 1000)
        sim_price = int(np.clip(sim_price, 12_000, 500_000))
        return pd.Series({
            "primary_topic": top_topic,
            "region": grp["region"].mode().iloc[0] if len(grp["region"].mode()) > 0 else "US",
            "lang": grp["desc_lang"].mode().iloc[0] if len(grp["desc_lang"].mode()) > 0 else "en",
            "pre_post_count": int(len(grp)),
            "median_views": med_v,
            "mean_views": float(grp["views"].mean()),
            "recent3_mean_views": float(recent3["views"].mean()),
            "mean_log_views": float(grp["log_views"].mean()),
            "median_log_views": float(grp["log_views"].median()),
            "std_log_views": float(grp["log_views"].std()) if len(grp) > 1 else 0.5,
            "recent3_mean_log_views": float(recent3["log_views"].mean()),
            "recent5_mean_log_views": float(grp.tail(5)["log_views"].mean()),
            "mean_like_rate": float(grp["like_rate"].mean()),
            "mean_comment_rate": float(grp["comment_rate"].mean()),
            "mean_share_rate": float(grp["share_rate"].mean()),
            "mean_save_rate": float(grp["save_rate"].mean()),
            "mean_eng_rate": float(grp["engagement_rate"].mean()),
            "avg_duration_sec": float(grp["duration_sec"].mean()),
            "avg_hashtag_count": float(grp["hashtag_count"].mean()),
            "avg_desc_len": float(grp["desc_len"].mean()),
            "transcript_rate": float(grp["has_transcript"].mean()),
            "ad_rate": float(grp["is_ad_int"].mean()),
            "ai_rate": float(grp["is_ai_int"].mean()),
            "last_post_dt": grp["dt"].max(),
            "days_since_last_at_cutoff": float((cutoff_ts - grp["dt"].max()).total_seconds() / 86400.0),
            "sim_cost_inr": sim_price,
        })

    pre_creators = pre_df.groupby("creator_id").apply(summarize_creator).reset_index()
    # Filter to creators with >= 3 pre-cutoff posts
    pre_creators = pre_creators[pre_creators["pre_post_count"] >= 3].copy()

    # Attach actual post-cutoff averages ONLY for offline backtesting ("Test the plan" check)
    post_stats = (
        post_df.groupby("creator_id")
        .agg(
            post_cutoff_count=("video_id", "count"),
            post_cutoff_mean_views=("views", "mean"),
            post_cutoff_median_views=("views", "median"),
            post_cutoff_mean_eng_rate=("engagement_rate", "mean"),
        )
        .reset_index()
    )
    creators_summary = pre_creators.merge(post_stats, on="creator_id", how="left")
    creators_summary["post_cutoff_count"] = creators_summary["post_cutoff_count"].fillna(0).astype(int)
    creators_summary.to_parquet(CREATORS_SUMMARY_PATH, index=False)
    print(f"Saved creators_summary: {creators_summary.shape}, with post-cutoff test posts: {(creators_summary['post_cutoff_count'] > 0).sum()}")


if __name__ == "__main__":
    main()
