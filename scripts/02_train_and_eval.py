"""
Train Influencer Intel prediction models (residual GBDT + 80% conformalized quantile intervals)
strictly on pre-cutoff posts, and run the 4 required evaluation checks on post-cutoff posts.
"""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    CREATORS_SUMMARY_PATH,
    CUTOFF_DATE,
    DEFAULT_BUDGET_INR,
    EVAL_RESULTS_PATH,
    MODELS_DIR,
    POSTS_FEATURES_PATH,
)

FEATURE_COLS = [
    "prev_post_count",
    "prev_mean_log_views",
    "prev_median_log_views",
    "prev_std_log_views",
    "prev_recent3_mean_log_views",
    "prev_recent5_mean_log_views",
    "prev_momentum",
    "prev_mean_like_rate",
    "prev_mean_comment_rate",
    "prev_mean_share_rate",
    "prev_mean_save_rate",
    "prev_mean_eng_rate",
    "days_since_last_post",
    "duration_sec",
    "hashtag_count",
    "desc_len",
    "has_transcript",
    "is_ad_int",
    "is_ai_int",
    "hour_of_day",
    "day_of_week",
    "topic_idx",
    "topic_30d_growth",
    "topic_30d_posts",
]


def select_portfolio_knapsack(candidates: pd.DataFrame, budget: int, score_col: str) -> pd.DataFrame:
    """Greedy value-per-rupee portfolio selection under budget."""
    c = candidates.copy()
    c["efficiency"] = c[score_col] / c["sim_cost_inr"]
    c = c.sort_values("efficiency", ascending=False)
    chosen = []
    spent = 0
    for _, row in c.iterrows():
        cost = int(row["sim_cost_inr"])
        if spent + cost <= budget:
            chosen.append(row)
            spent += cost
    return pd.DataFrame(chosen) if chosen else c.head(0)


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(POSTS_FEATURES_PATH).sort_values("dt").reset_index(drop=True)
    creators = pd.read_parquet(CREATORS_SUMMARY_PATH)

    cutoff_ts = pd.Timestamp(CUTOFF_DATE)
    train_full = df[df["dt"] < cutoff_ts].copy().reset_index(drop=True)
    test_df = df[df["dt"] >= cutoff_ts].copy().reset_index(drop=True)

    # Use last 1,500 pre-cutoff posts as temporal calibration split for CQR
    cal_size = min(1500, int(len(train_full) * 0.2))
    train_sub = train_full.iloc[:-cal_size].copy()
    cal_sub = train_full.iloc[-cal_size:].copy()

    print(f"Train (<2025-07-01): {len(train_full)} (sub={len(train_sub)}, cal={len(cal_sub)}) | Test (>=2025-07-01): {len(test_df)}")

    X_sub = train_sub[FEATURE_COLS]
    anchor_sub = train_sub["prev_recent3_mean_log_views"].values
    y_sub_res = train_sub["log_views"].values - anchor_sub

    X_cal = cal_sub[FEATURE_COLS]
    anchor_cal = cal_sub["prev_recent3_mean_log_views"].values
    y_cal = cal_sub["log_views"].values

    X_train = train_full[FEATURE_COLS]
    anchor_train = train_full["prev_recent3_mean_log_views"].values
    y_train_res = train_full["log_views"].values - anchor_train

    X_test = test_df[FEATURE_COLS]
    anchor_test = test_df["prev_recent3_mean_log_views"].values
    y_test = test_df["log_views"].values

    # 1. Fit regularized residual quantile models on train_sub for conformal calibration
    gb_params = dict(max_iter=120, learning_rate=0.04, max_depth=3, min_samples_leaf=50, l2_regularization=5.0, random_state=42)
    q10_cal_model = HistGradientBoostingRegressor(loss="quantile", quantile=0.10, **gb_params).fit(X_sub, y_sub_res)
    q90_cal_model = HistGradientBoostingRegressor(loss="quantile", quantile=0.90, **gb_params).fit(X_sub, y_sub_res)

    cal_low = anchor_cal + q10_cal_model.predict(X_cal)
    cal_high = anchor_cal + q90_cal_model.predict(X_cal)
    cal_scores = np.maximum(cal_low - y_cal, y_cal - cal_high)
    n_cal = len(cal_scores)
    q_level = min(max(np.ceil((n_cal + 1) * 0.80) / n_cal, 0.0), 1.0)
    cqr_margin = float(np.quantile(cal_scores, q_level))
    print(f"CQR 80% calibration margin on holdout (n={n_cal}): {cqr_margin:.4f} log-views")

    # 2. Fit final residual models on ALL pre-cutoff data (< 2025-07-01)
    point_model = HistGradientBoostingRegressor(loss="squared_error", **gb_params).fit(X_train, y_train_res)
    q10_model = HistGradientBoostingRegressor(loss="quantile", quantile=0.10, **gb_params).fit(X_train, y_train_res)
    q50_model = HistGradientBoostingRegressor(loss="quantile", quantile=0.50, **gb_params).fit(X_train, y_train_res)
    q90_model = HistGradientBoostingRegressor(loss="quantile", quantile=0.90, **gb_params).fit(X_train, y_train_res)

    bundle = {
        "feature_cols": FEATURE_COLS,
        "residual_anchor": "prev_recent3_mean_log_views",
        "point_model": point_model,
        "q10_model": q10_model,
        "q50_model": q50_model,
        "q90_model": q90_model,
        "cqr_margin": cqr_margin,
        "cutoff_date": CUTOFF_DATE,
    }
    joblib.dump(bundle, MODELS_DIR / "influencer_intel.joblib")

    # === CHECK 1 & 2: Test on later posts & Compare with 2 baselines ===
    pred_point = anchor_test + point_model.predict(X_test)
    pred_low80 = anchor_test + q10_model.predict(X_test) - cqr_margin
    pred_high80 = anchor_test + q90_model.predict(X_test) + cqr_margin

    # Baseline 1: Creator's own recent 3-post average (log_views)
    base_recent = anchor_test

    # Baseline 2: Zero-shot heuristic / prompt-style rule (weighted blend of creator overall median + topic prior)
    topic_medians = train_full.groupby("topic")["log_views"].median().to_dict()
    global_med = float(train_full["log_views"].median())
    base_llm_guess = (
        0.65 * test_df["prev_mean_log_views"].values
        + 0.35 * test_df["topic"].map(topic_medians).fillna(global_med).values
    )

    def metrics(y_true, y_pred):
        rmse = float(root_mean_squared_error(y_true, y_pred))
        mae = float(mean_absolute_error(y_true, y_pred))
        rho = float(spearmanr(y_true, y_pred).statistic)
        real_true = np.expm1(y_true)
        real_pred = np.expm1(y_pred)
        mdape = float(np.median(np.abs(real_true - real_pred) / np.maximum(real_true, 1.0)))
        return {"rmse_log": round(rmse, 4), "mae_log": round(mae, 4), "spearman_r": round(rho, 4), "median_ape": round(mdape, 4)}

    m_ours = metrics(y_test, pred_point)
    m_recent = metrics(y_test, base_recent)
    m_llm = metrics(y_test, base_llm_guess)

    # === CHECK 3: Check 80% confidence interval coverage ===
    raw_cov = float(np.mean((y_test >= (anchor_test + q10_model.predict(X_test))) & (y_test <= (anchor_test + q90_model.predict(X_test)))))
    cqr_cov = float(np.mean((y_test >= pred_low80) & (y_test <= pred_high80)))

    # === CHECK 4: Test the plan on post-cutoff posts (₹10,00,000 budget) ===
    test_creators = creators[creators["post_cutoff_count"] > 0].copy()
    topic_growth_latest = (
        train_full.sort_values("dt").groupby("topic")[["topic_30d_growth", "topic_30d_posts", "topic_idx"]].last().reset_index()
    )
    tc = test_creators.merge(topic_growth_latest, left_on="primary_topic", right_on="topic", how="left")
    tc["prev_post_count"] = tc["pre_post_count"]
    tc["prev_mean_log_views"] = tc["mean_log_views"]
    tc["prev_median_log_views"] = tc["median_log_views"]
    tc["prev_std_log_views"] = tc["std_log_views"]
    tc["prev_recent3_mean_log_views"] = tc["recent3_mean_log_views"]
    tc["prev_recent5_mean_log_views"] = tc["recent5_mean_log_views"]
    tc["prev_momentum"] = tc["recent3_mean_log_views"] - tc["mean_log_views"]
    tc["prev_mean_like_rate"] = tc["mean_like_rate"]
    tc["prev_mean_comment_rate"] = tc["mean_comment_rate"]
    tc["prev_mean_share_rate"] = tc["mean_share_rate"]
    tc["prev_mean_save_rate"] = tc["mean_save_rate"]
    tc["prev_mean_eng_rate"] = tc["mean_eng_rate"]
    tc["days_since_last_post"] = tc["days_since_last_at_cutoff"].clip(0.01, 365.0)
    tc["duration_sec"] = tc["avg_duration_sec"]
    tc["hashtag_count"] = tc["avg_hashtag_count"]
    tc["desc_len"] = tc["avg_desc_len"]
    tc["has_transcript"] = (tc["transcript_rate"] >= 0.5).astype(int)
    tc["is_ad_int"] = (tc["ad_rate"] >= 0.5).astype(int)
    tc["is_ai_int"] = (tc["ai_rate"] >= 0.5).astype(int)
    tc["hour_of_day"] = 14
    tc["day_of_week"] = 3
    tc["topic_idx"] = tc["topic_idx"].fillna(0).astype(int)
    tc["topic_30d_growth"] = tc["topic_30d_growth"].fillna(0.0)
    tc["topic_30d_posts"] = tc["topic_30d_posts"].fillna(10.0)

    tc["pred_log_views"] = tc["prev_recent3_mean_log_views"].values + point_model.predict(tc[FEATURE_COLS])
    tc["pred_views"] = np.expm1(tc["pred_log_views"])

    tc_clean = tc[(tc["mean_like_rate"] <= 0.35) & (tc["ai_rate"] < 0.5)].copy()
    our_picks = select_portfolio_knapsack(tc_clean, DEFAULT_BUDGET_INR, "pred_views")

    naive_sorted = tc.sort_values("mean_views", ascending=False)
    naive_picks = []
    spent_naive = 0
    for _, r in naive_sorted.iterrows():
        if spent_naive + int(r["sim_cost_inr"]) <= DEFAULT_BUDGET_INR:
            naive_picks.append(r)
            spent_naive += int(r["sim_cost_inr"])
    naive_picks_df = pd.DataFrame(naive_picks)

    our_real_views = float(our_picks["post_cutoff_mean_views"].sum())
    naive_real_views = float(naive_picks_df["post_cutoff_mean_views"].sum())
    our_spent = int(our_picks["sim_cost_inr"].sum())
    naive_spent = int(naive_picks_df["sim_cost_inr"].sum())

    test_eval = test_df[["views", "log_views", "topic"]].copy()
    test_eval["pred_log"] = pred_point
    test_eval["abs_err_log"] = np.abs(test_eval["log_views"] - test_eval["pred_log"])
    test_eval["bucket"] = pd.cut(
        test_eval["views"],
        bins=[0, 10_000, 100_000, 1_000_000, 1_000_000_000],
        labels=["<10K", "10K-100K", "100K-1M", ">1M (Viral)"],
    )
    failure_modes = (
        test_eval.groupby("bucket", observed=False)
        .agg(count=("views", "count"), mae_log=("abs_err_log", "mean"))
        .reset_index()
        .to_dict(orient="records")
    )

    results = {
        "dataset_source": "Shofo/shofo-tiktok-general-small (HuggingFace, public TikTok posts)",
        "cutoff_date": CUTOFF_DATE,
        "train_posts": int(len(train_full)),
        "test_posts": int(len(test_df)),
        "test_creators": int(len(test_creators)),
        "model_comparison": {
            "influencer_intel_gbdt": m_ours,
            "baseline_recent3_avg": m_recent,
            "baseline_zero_shot_prior": m_llm,
        },
        "confidence_interval_80": {
            "raw_quantile_coverage": round(raw_cov, 4),
            "cqr_calibrated_coverage": round(cqr_cov, 4),
            "cqr_margin_log": round(cqr_margin, 4),
        },
        "plan_backtest_10L_inr": {
            "budget_inr": DEFAULT_BUDGET_INR,
            "our_plan_creators": int(len(our_picks)),
            "our_plan_spent_inr": our_spent,
            "our_plan_actual_post_cutoff_views": round(our_real_views),
            "naive_top_creators_count": int(len(naive_picks_df)),
            "naive_top_spent_inr": naive_spent,
            "naive_top_actual_post_cutoff_views": round(naive_real_views),
            "lift_pct": round(((our_real_views - naive_real_views) / max(naive_real_views, 1.0)) * 100.0, 1),
        },
        "failure_modes_by_scale": failure_modes,
        "caveats": [
            "Engagement metrics (views, likes, comments, shares, saves) in the public archive were crawled at a later date (Jan 2026) rather than at a fixed 7-day post-publish window.",
            "Creator follower counts and real brand sponsorship rates are not present in the public archive; sponsorship prices in INR are simulated sub-linearly from historical median views.",
            "Small/mid posts (<100K views) from creators with prior viral hits have higher log-error because sudden drop-offs or off-topic posts are hard to predict from metadata alone.",
        ],
    }

    with open(EVAL_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n=== EVALUATION SUMMARY ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
