"""
Agent 3: Campaign Auditor
Checks whether each creator's numbers can be trusted (anomaly/inflation signals)
and whether their content suits the brand's campaign goal.
"""
import numpy as np
import pandas as pd


class CampaignAuditorAgent:
    def audit_creator(self, row: pd.Series, target_topics: list[str], avoid_ai: bool = False) -> dict:
        flags = []
        penalty = 0.0

        like_rate = float(row["mean_like_rate"])
        comment_rate = float(row["mean_comment_rate"])
        std_log = float(row["std_log_views"])
        ai_rate = float(row["ai_rate"])
        ad_rate = float(row["ad_rate"])
        posts = int(row["pre_post_count"])

        # 1. Unusual like-to-view ratio
        if like_rate > 0.25:
            flags.append(f"Unusually high like-to-view ratio ({like_rate*100:.1f}%) — check for engagement pod activity")
            penalty += 30.0
        elif like_rate < 0.006:
            flags.append(f"Very low like-to-view ratio ({like_rate*100:.2f}%) — passive/low-intent audience")
            penalty += 18.0

        # 2. Comment-to-like imbalance
        comment_to_like = comment_rate / max(like_rate, 1e-4)
        if comment_to_like < 0.002 and float(row["median_views"]) > 50_000:
            flags.append("Near-zero comments relative to likes — possible low organic discussion")
            penalty += 12.0

        # 3. High view volatility (one-hit wonder risk)
        if std_log > 1.75:
            flags.append(f"High view volatility (σ={std_log:.2f} log-views) — inconsistent reach")
            penalty += 15.0

        # 4. AI-generated or heavy ad saturation
        if ai_rate >= 0.35:
            flags.append(f"Frequent AI-generated media ({ai_rate*100:.0f}% of posts)")
            penalty += 35.0 if avoid_ai else 18.0
        if ad_rate >= 0.50:
            flags.append(f"High sponsored-ad density ({ad_rate*100:.0f}% of posts)")
            penalty += 15.0

        # 5. Thin history
        if posts <= 3:
            flags.append(f"Thin track record ({posts} prior posts)")
            penalty += 8.0

        trust_score = int(np.clip(round(100.0 - penalty), 15, 99))
        if trust_score >= 78:
            status = "Verified"
        elif trust_score >= 55:
            status = "Caution"
        else:
            status = "Flagged"

        # Brand-fit classification
        topic = str(row["primary_topic"])
        if not target_topics or topic in target_topics:
            brand_fit_score = 92 if topic in target_topics else 75
            fit_label = "Strong Fit" if topic in target_topics else "General Fit"
        else:
            brand_fit_score = 45
            fit_label = "Adjacent Niche"

        return {
            "audit_status": status,
            "trust_score": trust_score,
            "brand_fit_score": brand_fit_score,
            "fit_label": fit_label,
            "flags": flags,
            "audit_summary": "; ".join(flags) if flags else "Organic engagement ratios and consistent reach.",
        }
