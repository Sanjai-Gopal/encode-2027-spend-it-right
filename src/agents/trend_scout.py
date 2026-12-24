"""
Agent 1: Trend Scout
Forecasts which content topics are likely to grow in the coming weeks
using strictly pre-cutoff monthly time series (year_month < 2025-07).
"""
import numpy as np
import pandas as pd
from src.config import TOPIC_TIMESERIES_PATH, TOPICS


class TrendScoutAgent:
    def __init__(self, cutoff_ym: str = "2025-07"):
        self.cutoff_ym = cutoff_ym
        ts = pd.read_parquet(TOPIC_TIMESERIES_PATH)
        self.ts = ts[ts["year_month"] < cutoff_ym].copy()
        self.forecasts = self._compute_forecasts()

    def _compute_forecasts(self) -> dict:
        results = {}
        for topic in TOPICS:
            sub = self.ts[self.ts["topic"] == topic].sort_values("year_month").tail(12)
            if len(sub) < 3:
                results[topic] = {
                    "topic": topic,
                    "signal": "Steady",
                    "forecast_growth_pct": 0.0,
                    "momentum_score": 0.0,
                    "confidence": "Low",
                    "reason": "Limited historical volume before cutoff.",
                    "recent_monthly_posts": int(sub["post_count"].sum()) if len(sub) else 0,
                }
                continue

            y = np.log1p(sub["total_views"].values.astype(float))
            x = np.arange(len(y), dtype=float)
            # Weighted linear slope (more weight on recent months)
            w = np.linspace(0.5, 1.5, len(y))
            slope = float(np.polyfit(x, y, 1, w=w)[0])

            recent3 = float(sub.tail(3)["total_views"].mean())
            prior3 = float(sub.iloc[-6:-3]["total_views"].mean()) if len(sub) >= 6 else float(sub.head(3)["total_views"].mean())
            pct_change = ((recent3 - prior3) / max(prior3, 1.0)) * 100.0
            # Cap extreme percentage swings from sparse early months for clean scoring
            bounded_growth = float(np.clip(0.5 * (np.expm1(slope) * 100.0) + 0.5 * np.clip(pct_change, -40.0, 60.0), -35.0, 45.0))
            momentum_score = float(np.clip(bounded_growth / 35.0, -1.0, 1.0))

            if bounded_growth >= 6.0:
                signal = "Rising"
            elif bounded_growth <= -6.0:
                signal = "Cooling"
            else:
                signal = "Steady"

            conf = "High" if len(sub) >= 9 and sub["post_count"].tail(3).mean() >= 15 else "Medium"
            reason = (
                f"{topic} is {signal.lower()} ({bounded_growth:+.1f}% projected momentum) "
                f"across {int(sub['post_count'].tail(3).sum())} pre-cutoff posts in the last quarter."
            )
            results[topic] = {
                "topic": topic,
                "signal": signal,
                "forecast_growth_pct": round(bounded_growth, 1),
                "momentum_score": round(momentum_score, 3),
                "confidence": conf,
                "reason": reason,
                "recent_monthly_posts": int(sub["post_count"].tail(3).sum()),
            }
        return results

    def get_topic_forecast(self, topic: str) -> dict:
        return self.forecasts.get(topic, {
            "topic": topic,
            "signal": "Steady",
            "forecast_growth_pct": 0.0,
            "momentum_score": 0.0,
            "confidence": "Low",
            "reason": "No topic history available.",
            "recent_monthly_posts": 0,
        })

    def get_all_forecasts(self) -> list[dict]:
        return sorted(self.forecasts.values(), key=lambda d: d["forecast_growth_pct"], reverse=True)
