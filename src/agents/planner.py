"""
Co-Pilot Orchestrator:
- Parses plain-English campaign goals (no forms or filters)
- Runs Trend Scout, Influencer Intel, and Campaign Auditor
- Resolves inter-agent conflicts explicitly
- Optimizes budget allocation (1-3 posts per creator)
- Handles natural-language pushback ("Why not CR-XXXX?", "Cut budget to ₹6,00,000", etc.)
"""
import re
import numpy as np
import pandas as pd

from src.config import CREATORS_SUMMARY_PATH, DEFAULT_BUDGET_INR, TOPIC_KEYWORDS, TOPICS
from src.agents.trend_scout import TrendScoutAgent
from src.agents.influencer_intel import InfluencerIntelAgent
from src.agents.campaign_auditor import CampaignAuditorAgent


def parse_inr_budget(text: str, default: int = DEFAULT_BUDGET_INR) -> int:
    t = text.lower().replace(",", "").strip()
    # Match "10 lakh", "6.5 lakhs", "10l"
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:lakh|lakhs|lac|lacs|l)\b", t)
    if m:
        return int(float(m.group(1)) * 100_000)
    # Match "500k"
    m = re.search(r"(\d+(?:\.\d+)?)\s*k\b", t)
    if m:
        return int(float(m.group(1)) * 1_000)
    # Match "₹1000000" or "rs 600000" or plain 5-8 digit number
    m = re.search(r"(?:₹|rs\.?|inr)?\s*(\d{5,8})\b", t)
    if m:
        return int(m.group(1))
    return default


def infer_topics_from_goal(goal_text: str) -> tuple[list[str], list[str]]:
    t = goal_text.lower()
    scores = {}
    for topic, kws in TOPIC_KEYWORDS.items():
        s = sum(1 for kw in kws if kw in t)
        if topic.lower().split("&")[0].strip() in t:
            s += 2
        if s > 0:
            scores[topic] = s
    # Domain-specific semantic hints
    if any(w in t for w in ["sunscreen", "spf", "skincare", "serum", "cosmetic", "beauty"]):
        scores["Beauty & Skincare"] = scores.get("Beauty & Skincare", 0) + 3
    if any(w in t for w in ["college", "campus", "student", "gen-z", "youth"]):
        scores["Education & Career"] = scores.get("Education & Career", 0) + 2
        scores["Fashion & Style"] = scores.get("Fashion & Style", 0) + 1
    if any(w in t for w in ["protein", "gym", "running", "supplement", "energy drink"]):
        scores["Fitness & Sports"] = scores.get("Fitness & Sports", 0) + 3
    if any(w in t for w in ["snack", "coffee", "beverage", "food", "restaurant"]):
        scores["Food & Cooking"] = scores.get("Food & Cooking", 0) + 3
    if any(w in t for w in ["app", "laptop", "saas", "gadget", "headphones", "ai tool"]):
        scores["Tech & Gaming"] = scores.get("Tech & Gaming", 0) + 3

    target_topics = [k for k, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)][:3]
    avoid_topics = []
    for topic in TOPICS:
        first_word = topic.lower().split("&")[0].strip()
        if f"no {first_word}" in t or f"avoid {first_word}" in t:
            avoid_topics.append(topic)
    return target_topics, avoid_topics


class CampaignCopilot:
    def __init__(self):
        self.trend_scout = TrendScoutAgent()
        self.influencer_intel = InfluencerIntelAgent()
        self.auditor = CampaignAuditorAgent()
        self.creators_raw = pd.read_parquet(CREATORS_SUMMARY_PATH)
        self.topic_forecasts = {f["topic"]: f for f in self.trend_scout.get_all_forecasts()}
        self.creators_pred = self.influencer_intel.predict_creators(self.creators_raw, self.topic_forecasts)

    def parse_goal(self, goal_text: str) -> dict:
        budget = parse_inr_budget(goal_text, DEFAULT_BUDGET_INR)
        target_topics, avoid_topics = infer_topics_from_goal(goal_text)
        t = goal_text.lower()
        objective = "engagement" if any(w in t for w in ["engagement", "comments", "saves", "trust", "conversion"]) else "balanced"
        avoid_ai = any(w in t for w in ["no ai", "avoid ai", "authentic", "human only"])
        strict_safety = any(w in t for w in ["strict", "safe", "verified only", "no flagged"])

        clarifying_question = None
        if not target_topics:
            clarifying_question = (
                "I inferred a general awareness campaign. Are you targeting a specific niche "
                "(e.g., Beauty & Skincare, Tech, or Fitness) or prioritizing saves/engagement over raw views?"
            )

        return {
            "raw_goal": goal_text,
            "budget_inr": budget,
            "target_topics": target_topics,
            "avoid_topics": avoid_topics,
            "objective": objective,
            "avoid_ai": avoid_ai,
            "strict_safety": strict_safety,
            "clarifying_question": clarifying_question,
        }

    def _score_creators(self, parsed_goal: dict, forced_include: list[str] | None = None, forced_exclude: list[str] | None = None) -> tuple[pd.DataFrame, list[dict]]:
        forced_include = set(forced_include or [])
        forced_exclude = set(forced_exclude or [])
        target_topics = parsed_goal["target_topics"]
        avoid_topics = set(parsed_goal["avoid_topics"])
        objective = parsed_goal["objective"]
        avoid_ai = parsed_goal["avoid_ai"]
        strict_safety = parsed_goal["strict_safety"]

        df = self.creators_pred.copy()
        # Filter to target topics if specified (keep forced_include and top general creators as fallback)
        if target_topics:
            mask = df["primary_topic"].isin(target_topics) | df["creator_id"].isin(forced_include)
            if mask.sum() >= 15:
                df = df[mask].copy()
        if avoid_topics:
            df = df[~df["primary_topic"].isin(avoid_topics) | df["creator_id"].isin(forced_include)].copy()

        # Pre-filter top 80 by predicted efficiency to keep audit fast and focused
        df["raw_eff"] = df["pred_views"] / df["sim_cost_inr"]
        top_df = df.sort_values("raw_eff", ascending=False).head(80)
        if forced_include:
            extra = df[df["creator_id"].isin(forced_include)]
            top_df = pd.concat([top_df, extra]).drop_duplicates(subset=["creator_id"])

        rows = []
        conflicts = []
        for _, r in top_df.iterrows():
            cid = r["creator_id"]
            if cid in forced_exclude:
                continue
            tf = self.topic_forecasts.get(r["primary_topic"], {})
            audit = self.auditor.audit_creator(r, target_topics, avoid_ai=avoid_ai)

            # Conflict detection & resolution between the 3 agents
            trend_rising = tf.get("signal") == "Rising"
            intel_strong = float(r["lift_vs_usual_pct"]) >= 5.0 or float(r["pred_views"]) >= 500_000
            audit_risk = audit["audit_status"] in ("Caution", "Flagged")

            conflict_note = ""
            safety_multiplier = 1.0
            max_posts = 2

            if (trend_rising or intel_strong) and audit_risk:
                if audit["audit_status"] == "Flagged":
                    safety_multiplier = 0.0 if strict_safety else 0.35
                    max_posts = 1
                    conflict_note = (
                        f"Disagreement on {cid}: Trend Scout/Intel see upside ({r['primary_topic']} "
                        f"{tf.get('forecast_growth_pct', 0):+.1f}%, {r['pred_views']:,} est. views), "
                        f"but Campaign Auditor flagged risk ({audit['audit_summary']}). "
                        f"Resolution: {'Excluded (strict safety)' if strict_safety else 'Down-weighted by 65% and capped to 1 test post'}."
                    )
                else:
                    safety_multiplier = 0.72
                    max_posts = 1
                    conflict_note = (
                        f"Tension on {cid}: Strong predicted reach ({r['pred_views']:,} views), "
                        f"but Auditor noted caution ({audit['audit_summary']}). "
                        f"Resolution: Down-weighted by 28% and capped to 1 post to limit downside."
                    )
                conflicts.append({"creator_id": cid, "note": conflict_note, "status": audit["audit_status"]})
            elif tf.get("signal") == "Cooling" and intel_strong:
                safety_multiplier = 0.88
                conflict_note = (
                    f"Tension on {cid}: Topic {r['primary_topic']} is cooling ({tf.get('forecast_growth_pct', 0):+.1f}%), "
                    f"but creator's own recent momentum is strong. Resolution: Applied modest 12% topic-cooling discount."
                )

            trend_mult = 1.0 + 0.20 * float(tf.get("momentum_score", 0.0))
            fit_mult = 1.15 if audit["fit_label"] == "Strong Fit" else (0.85 if audit["fit_label"] == "Adjacent Niche" else 1.0)
            if objective == "engagement":
                base_val = float(r["pred_views"]) * (0.4 + 12.0 * float(r["mean_eng_rate"]))
            else:
                base_val = float(r["pred_views"]) * (1.0 + 2.5 * float(r["mean_eng_rate"]))

            effective_score = base_val * trend_mult * fit_mult * safety_multiplier
            if cid in forced_include:
                effective_score *= 100.0  # honor manager's explicit override

            rows.append({
                "creator_id": cid,
                "primary_topic": r["primary_topic"],
                "region": r["region"],
                "pre_post_count": int(r["pre_post_count"]),
                "median_views": int(r["median_views"]),
                "pred_views": int(r["pred_views"]),
                "low_80_views": int(r["low_80_views"]),
                "high_80_views": int(r["high_80_views"]),
                "lift_vs_usual_pct": float(r["lift_vs_usual_pct"]),
                "mean_eng_rate": round(float(r["mean_eng_rate"]) * 100, 2),
                "sim_cost_inr": int(r["sim_cost_inr"]),
                "trend_signal": tf.get("signal", "Steady"),
                "trend_growth_pct": float(tf.get("forecast_growth_pct", 0.0)),
                "audit_status": audit["audit_status"],
                "trust_score": audit["trust_score"],
                "fit_label": audit["fit_label"],
                "audit_flags": audit["flags"],
                "intel_reason": r["intel_reason"],
                "conflict_note": conflict_note,
                "max_posts": max_posts,
                "effective_score": effective_score,
            })

        scored_df = pd.DataFrame(rows)
        return scored_df, conflicts

    def build_plan(self, goal_text: str, forced_include: list[str] | None = None, forced_exclude: list[str] | None = None, budget_override: int | None = None) -> dict:
        parsed = self.parse_goal(goal_text)
        if budget_override is not None:
            parsed["budget_inr"] = int(budget_override)
        budget = parsed["budget_inr"]

        scored_df, conflicts = self._score_creators(parsed, forced_include, forced_exclude)
        if scored_df.empty:
            return {"error": "No matching creators found for those constraints."}

        # Greedy marginal-ROI allocation allowing 1-2 posts per creator with diminishing returns
        post_multipliers = {1: 1.0, 2: 0.85}
        candidates = []
        for _, r in scored_df.iterrows():
            if r["effective_score"] <= 0:
                continue
            for p_idx in range(1, int(r["max_posts"]) + 1):
                mult = post_multipliers[p_idx]
                candidates.append({
                    "creator_id": r["creator_id"],
                    "post_num": p_idx,
                    "cost": int(r["sim_cost_inr"]),
                    "marginal_score": r["effective_score"] * mult,
                    "marginal_eff": (r["effective_score"] * mult) / int(r["sim_cost_inr"]),
                })

        cand_df = pd.DataFrame(candidates).sort_values("marginal_eff", ascending=False)
        spent = 0
        post_counts: dict[str, int] = {}
        for _, c in cand_df.iterrows():
            cid = c["creator_id"]
            if post_counts.get(cid, 0) + 1 != c["post_num"]:
                continue
            if spent + int(c["cost"]) <= budget:
                post_counts[cid] = c["post_num"]
                spent += int(c["cost"])
            if len(post_counts) >= 12 and spent >= budget * 0.92:
                break

        selected = []
        total_pred_views = 0
        total_low_views = 0
        total_high_views = 0
        total_pred_eng = 0

        scored_map = scored_df.set_index("creator_id").to_dict(orient="index")
        for cid, n_posts in post_counts.items():
            info = scored_map[cid]
            mult_sum = sum(post_multipliers[i] for i in range(1, n_posts + 1))
            est_views = int(round(info["pred_views"] * mult_sum))
            est_low = int(round(info["low_80_views"] * mult_sum))
            est_high = int(round(info["high_80_views"] * mult_sum))
            est_eng = int(round(est_views * (info["mean_eng_rate"] / 100.0)))
            alloc_inr = int(info["sim_cost_inr"]) * n_posts

            total_pred_views += est_views
            total_low_views += est_low
            total_high_views += est_high
            total_pred_eng += est_eng

            why = (
                f"Back for {n_posts} post{'s' if n_posts > 1 else ''}. "
                f"{info['intel_reason']} "
                f"Topic ({info['primary_topic']}) is {info['trend_signal'].lower()} ({info['trend_growth_pct']:+.1f}%). "
                f"Auditor: {info['audit_status']} ({info['trust_score']}/100 trust)."
            )
            if info["conflict_note"]:
                why += f" [{info['conflict_note']}]"

            selected.append({
                "creator_id": cid,
                **info,
                "recommended_posts": n_posts,
                "allocated_inr": alloc_inr,
                "expected_views_total": est_views,
                "expected_low80_total": est_low,
                "expected_high80_total": est_high,
                "expected_engagements_total": est_eng,
                "recommendation_reason": why,
            })

        selected.sort(key=lambda x: x["allocated_inr"], reverse=True)

        # Runners-up ("What was given up" / alternatives)
        runners_up = [
            {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.to_dict().items()}
            for _, r in scored_df.sort_values("effective_score", ascending=False).iterrows()
            if r["creator_id"] not in post_counts
        ][:8]

        what_given_up = []
        if runners_up:
            top_alt = runners_up[0]
            what_given_up.append(
                f"Skipped {top_alt['creator_id']} ({top_alt['primary_topic']}, ₹{top_alt['sim_cost_inr']:,}/post) "
                f"and {len(runners_up)-1} other candidates because their marginal views-per-rupee or audit trust was lower."
            )
        flagged_skipped = [c for c in conflicts if c["status"] == "Flagged"]
        if flagged_skipped:
            what_given_up.append(
                f"Down-weighted or excluded {len(flagged_skipped)} high-reach creator(s) flagged by Campaign Auditor for unusual engagement ratios."
            )

        what_could_prove_wrong = [
            "Viral shock risk: 80% reach intervals are calibrated on pre-cutoff posts, but sudden algorithm spikes (>5M) or topic fatigue can push actuals outside the band.",
            "Simulated pricing: Creator sponsorship rates in INR are simulated sub-linearly from historical median views; actual creator quotes may shift optimal post counts.",
            "Crawl-time metric lag: Public dataset views/likes were captured at archive crawl time rather than a uniform 7-day post-publish window.",
        ]

        return {
            "goal": parsed,
            "budget_inr": budget,
            "spent_inr": spent,
            "remaining_inr": budget - spent,
            "summary": {
                "creators_backed": len(selected),
                "total_posts": sum(post_counts.values()),
                "expected_views": total_pred_views,
                "expected_low_80": total_low_views,
                "expected_high_80": total_high_views,
                "expected_engagements": total_pred_eng,
                "blended_cpv_inr": round(spent / max(total_pred_views / 1000.0, 1.0), 2),
            },
            "selected_creators": selected,
            "runners_up": runners_up,
            "conflicts_resolved": conflicts[:5],
            "what_was_given_up": what_given_up,
            "what_could_prove_wrong": what_could_prove_wrong,
            "topic_forecasts": [self.topic_forecasts[t] for t in (parsed["target_topics"] or TOPICS[:4])],
        }

    def explain_creator(self, creator_id: str, current_plan: dict) -> dict:
        """Answer 'Why not CR-XXXX?' or explain a specific creator's status."""
        cid = creator_id.upper().strip()
        row = self.creators_pred[self.creators_pred["creator_id"] == cid]
        if row.empty:
            return {"found": False, "answer": f"Creator {cid} was not found in the pre-cutoff catalog."}
        r = row.iloc[0]
        tf = self.topic_forecasts.get(r["primary_topic"], {})
        audit = self.auditor.audit_creator(r, current_plan["goal"]["target_topics"], avoid_ai=current_plan["goal"]["avoid_ai"])

        in_plan = any(c["creator_id"] == cid for c in current_plan["selected_creators"])
        if in_plan:
            sel = next(c for c in current_plan["selected_creators"] if c["creator_id"] == cid)
            answer = (
                f"{cid} IS already in your plan for {sel['recommended_posts']} post(s) at ₹{sel['allocated_inr']:,}. "
                f"{sel['recommendation_reason']}"
            )
        else:
            reasons = []
            if current_plan["goal"]["target_topics"] and r["primary_topic"] not in current_plan["goal"]["target_topics"]:
                reasons.append(f"niche mismatch ({r['primary_topic']} vs target {', '.join(current_plan['goal']['target_topics'])})")
            if audit["audit_status"] != "Verified":
                reasons.append(f"Campaign Auditor rated {audit['audit_status']} ({audit['trust_score']}/100: {audit['audit_summary']})")
            if int(r["sim_cost_inr"]) > current_plan["remaining_inr"]:
                reasons.append(f"simulated cost ₹{int(r['sim_cost_inr']):,} would require displacing higher-efficiency picks")
            if not reasons:
                reasons.append("other creators delivered higher predicted views-per-rupee under the current budget")

            answer = (
                f"Why {cid} wasn't selected: " + "; ".join(reasons) + ". "
                f"Influencer Intel predicts {int(r['pred_views']):,} views (80% range: {int(r['low_80_views']):,}–{int(r['high_80_views']):,}), "
                f"topic {r['primary_topic']} is {tf.get('signal', 'Steady')} ({tf.get('forecast_growth_pct', 0):+.1f}%). "
                f"You can force-include {cid} if you want to override."
            )
        return {
            "found": True,
            "creator_id": cid,
            "in_plan": in_plan,
            "answer": answer,
            "sim_cost_inr": int(r["sim_cost_inr"]),
            "pred_views": int(r["pred_views"]),
            "audit_status": audit["audit_status"],
            "trust_score": audit["trust_score"],
        }

    def refine_plan(self, current_plan: dict, message: str) -> dict:
        """Adapt the plan from plain-language pushback."""
        msg = message.strip()
        low = msg.lower()
        goal_text = current_plan["goal"]["raw_goal"]
        budget = current_plan["budget_inr"]
        forced_include = []
        forced_exclude = []

        # Check for "Why not CR-XXXX?"
        m_cid = re.search(r"(CR-[A-F0-9]{8})", msg.upper())
        if m_cid and any(w in low for w in ["why not", "what about", "explain", "check"]):
            explanation = self.explain_creator(m_cid.group(1), current_plan)
            return {
                "action": "explain_creator",
                "assistant_message": explanation["answer"],
                "creator_detail": explanation,
                "plan": current_plan,
            }

        # Check for force include/exclude
        if m_cid and any(w in low for w in ["include", "add", "back", "use"]):
            forced_include.append(m_cid.group(1))
        elif m_cid and any(w in low for w in ["remove", "drop", "exclude", "skip"]):
            forced_exclude.append(m_cid.group(1))

        # Check for budget change ("Cut the budget to ₹6,00,000", "increase budget to 15 lakh")
        if any(w in low for w in ["budget", "cut", "reduce", "increase", "lakh", "₹", "rs", "k"]):
            new_b = parse_inr_budget(msg, budget)
            if new_b != budget:
                budget = new_b

        # Append refinement modifiers to goal text if changing objective/safety
        updated_goal = goal_text
        if any(w in low for w in ["engagement", "trust", "comments", "saves"]):
            updated_goal += " prioritize engagement"
        if any(w in low for w in ["strict", "safe", "verified only", "no flagged"]):
            updated_goal += " strict verified only"
        if any(w in low for w in ["no ai", "avoid ai"]):
            updated_goal += " no ai"

        new_plan = self.build_plan(
            updated_goal,
            forced_include=forced_include,
            forced_exclude=forced_exclude,
            budget_override=budget,
        )
        summary_msg = (
            f"Updated plan for ₹{new_plan['budget_inr']:,}: backing {new_plan['summary']['creators_backed']} creators "
            f"({new_plan['summary']['total_posts']} posts) for {new_plan['summary']['expected_views']:,} expected views "
            f"(80% range: {new_plan['summary']['expected_low_80']:,}–{new_plan['summary']['expected_high_80']:,})."
        )
        return {
            "action": "plan_updated",
            "assistant_message": summary_msg,
            "plan": new_plan,
        }
