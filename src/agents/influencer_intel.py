"""
Agent 2: Influencer Intel
Uses the trained GBDT residual + Conformalized Quantile Regression (80% interval) model
to predict how each creator's next posts are likely to perform compared with their usual posts.
"""
import joblib
import numpy as np
import pandas as pd
from src.config import MODELS_DIR, TOPICS


class InfluencerIntelAgent:
    def __init__(self):
        bundle = joblib.load(MODELS_DIR / "influencer_intel.joblib")
        self.feature_cols = bundle["feature_cols"]
        self.point_model = bundle["point_model"]
        self.q10_model = bundle["q10_model"]
        self.q50_model = bundle["q50_model"]
        self.q90_model = bundle["q90_model"]
        self.cqr_margin = float(bundle["cqr_margin"])
        self.topic_to_idx = {t: i for i, t in enumerate(TOPICS)}

    def predict_creators(self, creators_df: pd.DataFrame, topic_forecasts: dict) -> pd.DataFrame:
        df = creators_df.copy()
        df["prev_post_count"] = df["pre_post_count"]
        df["prev_mean_log_views"] = df["mean_log_views"]
        df["prev_median_log_views"] = df["median_log_views"]
        df["prev_std_log_views"] = df["std_log_views"]
        df["prev_recent3_mean_log_views"] = df["recent3_mean_log_views"]
        df["prev_recent5_mean_log_views"] = df["recent5_mean_log_views"]
        df["prev_momentum"] = df["recent3_mean_log_views"] - df["mean_log_views"]
        df["prev_mean_like_rate"] = df["mean_like_rate"]
        df["prev_mean_comment_rate"] = df["mean_comment_rate"]
        df["prev_mean_share_rate"] = df["mean_share_rate"]
        df["prev_mean_save_rate"] = df["mean_save_rate"]
        df["prev_mean_eng_rate"] = df["mean_eng_rate"]
        df["days_since_last_post"] = df["days_since_last_at_cutoff"].clip(0.01, 365.0)
        df["duration_sec"] = df["avg_duration_sec"]
        df["hashtag_count"] = df["avg_hashtag_count"]
        df["desc_len"] = df["avg_desc_len"]
        df["has_transcript"] = (df["transcript_rate"] >= 0.5).astype(int)
        df["is_ad_int"] = (df["ad_rate"] >= 0.5).astype(int)
        df["is_ai_int"] = (df["ai_rate"] >= 0.5).astype(int)
        df["hour_of_day"] = 14
        df["day_of_week"] = 3
        df["topic_idx"] = df["primary_topic"].map(self.topic_to_idx).fillna(0).astype(int)
        df["topic_30d_growth"] = df["primary_topic"].map(
            lambda t: topic_forecasts.get(t, {}).get("momentum_score", 0.0) * 0.35
        )
        df["topic_30d_posts"] = df["primary_topic"].map(
            lambda t: max(topic_forecasts.get(t, {}).get("recent_monthly_posts", 30) / 3.0, 1.0)
        )

        X = df[self.feature_cols]
        anchor = df["prev_recent3_mean_log_views"].values

        pred_log = anchor + self.point_model.predict(X)
        low80_log = anchor + self.q10_model.predict(X) - self.cqr_margin
        high80_log = anchor + self.q90_model.predict(X) + self.cqr_margin

        # Ensure monotonicity low <= point <= high
        low80_log = np.minimum(low80_log, pred_log)
        high80_log = np.maximum(high80_log, pred_log)

        df["pred_views"] = np.expm1(pred_log).round().astype(int)
        df["low_80_views"] = np.expm1(low80_log).round().astype(int)
        df["high_80_views"] = np.expm1(high80_log).round().astype(int)
        df["lift_vs_usual_pct"] = (
            (df["pred_views"] - df["median_views"].clip(lower=1.0)) / df["median_views"].clip(lower=1.0) * 100.0
        ).round(1)
        df["pred_engagements"] = (df["pred_views"] * df["mean_eng_rate"]).round().astype(int)
        df["uncertainty_ratio"] = (df["high_80_views"] / df["low_80_views"].clip(lower=1)).round(2)

        def build_reason(row) -> str:
            posts = int(row["pre_post_count"])
            lift = float(row["lift_vs_usual_pct"])
            u_ratio = float(row["uncertainty_ratio"])
            if lift >= 10:
                perf = f"trending +{lift:.0f}% above their usual median"
            elif lift <= -10:
                perf = f"forecast {lift:.0f}% below their historical median"
            else:
                perf = "steady near their usual baseline"

            if posts <= 4 or u_ratio >= 8.0:
                conf_txt = f"Wide 80% reach band because they have only {posts} prior posts."
            elif u_ratio <= 3.5 and posts >= 8:
                conf_txt = f"Tight 80% band backed by {posts} consistent prior posts."
            else:
                conf_txt = f"Moderate uncertainty across {posts} prior posts."
            return f"Expected next post is {perf}. {conf_txt}"

        df["intel_reason"] = df.apply(build_reason, axis=1)
        return df
