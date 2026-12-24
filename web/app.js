let currentPlan = null;

const fmtNum = (n) => Number(n || 0).toLocaleString("en-IN");
const fmtINR = (n) => "₹" + Number(n || 0).toLocaleString("en-IN");
const fmtCompact = (n) => {
  n = Number(n || 0);
  if (n >= 1e9) return (n / 1e9).toFixed(2) + "B";
  if (n >= 1e6) return (n / 1e6).toFixed(2) + "M";
  if (n >= 1e3) return (n / 1e3).toFixed(1) + "K";
  return String(n);
};

async function buildPlan(goalText) {
  const btn = document.getElementById("btnPlan");
  btn.disabled = true;
  btn.textContent = "Planning...";
  try {
    const res = await fetch("/api/plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ goal: goalText }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Failed to build plan");
    currentPlan = data.plan;
    document.getElementById("pushbackLog").innerHTML = "";
    renderPlan(currentPlan);
  } catch (err) {
    alert(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Build Plan";
  }
}

async function sendPushback(message) {
  if (!currentPlan || !message.trim()) return;
  appendLog("user", message);
  const input = document.getElementById("pushbackInput");
  input.value = "";
  try {
    const res = await fetch("/api/refine", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ current_plan: currentPlan, message }),
    });
    const data = await res.json();
    appendLog("ai", data.assistant_message);
    if (data.action === "plan_updated" && data.plan) {
      currentPlan = data.plan;
      renderPlan(currentPlan);
    }
  } catch (err) {
    appendLog("ai", "Error: " + err.message);
  }
}

function appendLog(role, text) {
  const log = document.getElementById("pushbackLog");
  const div = document.createElement("div");
  div.className = `msg ${role === "user" ? "msg-user" : "msg-ai"}`;
  div.textContent = text;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

function renderPlan(plan) {
  document.getElementById("workspace").classList.remove("hidden");
  document.getElementById("btnApprove").classList.remove("hidden");

  // Narrative bar
  const topics = plan.goal.target_topics.length ? plan.goal.target_topics.join(", ") : "General Awareness";
  let narHtml = `<strong>Inferred Strategy:</strong> Targeting <strong>${topics}</strong> with a <strong>${fmtINR(plan.budget_inr)}</strong> budget (objective: <strong>${plan.goal.objective}</strong>).`;
  if (plan.goal.clarifying_question) {
    narHtml += `<div class="clarify-box"><strong>Quick check:</strong> ${plan.goal.clarifying_question}</div>`;
  }
  document.getElementById("narrativeBar").innerHTML = narHtml;

  // KPI grid
  const s = plan.summary;
  document.getElementById("kpiGrid").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Allocated Budget (Simulated INR)</div>
      <div class="kpi-value">${fmtINR(plan.spent_inr)}</div>
      <div class="kpi-sub">of ${fmtINR(plan.budget_inr)} · ${fmtINR(plan.remaining_inr)} unspent</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Expected Reach (80% CQR Band)</div>
      <div class="kpi-value">${fmtCompact(s.expected_views)}</div>
      <div class="kpi-sub">${fmtCompact(s.expected_low_80)} – ${fmtCompact(s.expected_high_80)} views</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Expected Engagements</div>
      <div class="kpi-value">${fmtCompact(s.expected_engagements)}</div>
      <div class="kpi-sub">Blended Cost/1K views: ₹${s.blended_cpv_inr}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Portfolio Mix</div>
      <div class="kpi-value">${s.creators_backed} Creators</div>
      <div class="kpi-sub">${s.total_posts} total sponsored posts</div>
    </div>
  `;

  // Creator cards
  const listEl = document.getElementById("creatorList");
  listEl.innerHTML = plan.selected_creators.map((c) => {
    const auditCls = c.audit_status === "Verified" ? "badge-ok" : (c.audit_status === "Caution" ? "badge-warn" : "badge-danger");
    return `
      <div class="creator-card">
        <div class="creator-top">
          <div class="creator-id">
            <span>${c.creator_id}</span>
            <span class="badge badge-topic">${c.primary_topic}</span>
            <span class="badge ${auditCls}">${c.audit_status} (${c.trust_score}/100)</span>
            <span class="badge badge-sim">${c.trend_signal} ${c.trend_growth_pct >= 0 ? "+" : ""}${c.trend_growth_pct}%</span>
          </div>
          <div class="creator-spend">${c.recommended_posts} post${c.recommended_posts > 1 ? "s" : ""} · ${fmtINR(c.allocated_inr)}</div>
        </div>
        <div class="creator-metrics">
          <div>Expected Views<strong>${fmtCompact(c.expected_views_total)}</strong></div>
          <div>80% Confidence Range<strong>${fmtCompact(c.expected_low80_total)} – ${fmtCompact(c.expected_high80_total)}</strong></div>
          <div>Eng. Rate / History<strong>${c.mean_eng_rate}% · ${c.pre_post_count} posts</strong></div>
        </div>
        <p class="creator-reason">${c.recommendation_reason}</p>
        <div class="creator-actions">
          <button class="btn-mini" type="button" onclick="sendPushback('Remove ${c.creator_id}')">Drop Creator</button>
          <button class="btn-mini" type="button" onclick="sendPushback('Why not ${c.creator_id}?')">Explain 3-Agent Score</button>
        </div>
      </div>
    `;
  }).join("");

  // Conflicts, Given Up, What Could Prove Wrong
  const conflictsEl = document.getElementById("conflictsBox");
  if (plan.conflicts_resolved.length === 0) {
    conflictsEl.innerHTML = `<div class="stack-item info">All 3 agents agreed on the top selected creators; no risky overrides were required.</div>`;
  } else {
    conflictsEl.innerHTML = plan.conflicts_resolved.map((x) => `<div class="stack-item">${x.note}</div>`).join("");
  }

  document.getElementById("givenUpBox").innerHTML = plan.what_was_given_up
    .map((t) => `<div class="stack-item info">${t}</div>`).join("");
  document.getElementById("wrongBox").innerHTML = plan.what_could_prove_wrong
    .map((t) => `<div class="stack-item">${t}</div>`).join("");

  // Runners-up
  document.getElementById("runnersUpBox").innerHTML = plan.runners_up.slice(0, 5).map((r) => `
    <div class="runner-row">
      <div>
        <strong>${r.creator_id}</strong> · ${r.primary_topic} (${fmtINR(r.sim_cost_inr)}/post)
        <div class="muted" style="margin:0">${fmtCompact(r.pred_views)} est. views · ${r.audit_status}</div>
      </div>
      <div style="display:flex;gap:6px;">
        <button class="btn-mini" type="button" onclick="sendPushback('Why not ${r.creator_id}?')">Why not?</button>
        <button class="btn-mini" type="button" onclick="sendPushback('Include ${r.creator_id}')">Include</button>
      </div>
    </div>
  `).join("");
}

// Event listeners
document.getElementById("btnPlan").addEventListener("click", () => {
  const g = document.getElementById("goalInput").value;
  if (g.trim()) buildPlan(g);
});

document.querySelectorAll(".chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    const g = btn.getAttribute("data-goal");
    document.getElementById("goalInput").value = g;
    buildPlan(g);
  });
});

document.getElementById("btnRefine").addEventListener("click", () => {
  sendPushback(document.getElementById("pushbackInput").value);
});
document.getElementById("pushbackInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter") sendPushback(e.target.value);
});
document.querySelectorAll(".chip-sm").forEach((btn) => {
  btn.addEventListener("click", () => sendPushback(btn.getAttribute("data-msg")));
});

// Model Eval modal
document.getElementById("btnEval").addEventListener("click", async () => {
  document.getElementById("evalModal").classList.remove("hidden");
  const res = await fetch("/api/eval");
  const ev = await res.json();
  const mc = ev.model_comparison;
  const ci = ev.confidence_interval_80;
  const bt = ev.plan_backtest_10L_inr;
  document.getElementById("evalBody").innerHTML = `
    <p class="muted"><strong>Dataset:</strong> ${ev.dataset_source} | <strong>Temporal Split:</strong> Train &lt; 2025-07-01 (${fmtNum(ev.train_posts)} posts), Test &ge; 2025-07-01 (${fmtNum(ev.test_posts)} posts across ${ev.test_creators} creators)</p>
    <h4>1 &amp; 2. Out-of-Time Accuracy vs. Two Baselines</h4>
    <table class="eval-table">
      <tr><th>Model</th><th>RMSE (log)</th><th>MAE (log)</th><th>Spearman ρ</th><th>Median APE</th></tr>
      <tr><td><strong>Influencer Intel (Trained Residual GBDT)</strong></td><td>${mc.influencer_intel_gbdt.rmse_log}</td><td>${mc.influencer_intel_gbdt.mae_log}</td><td><strong>${mc.influencer_intel_gbdt.spearman_r}</strong></td><td><strong>${(mc.influencer_intel_gbdt.median_ape*100).toFixed(1)}%</strong></td></tr>
      <tr><td>Baseline 1: Creator Recent 3-Post Avg</td><td>${mc.baseline_recent3_avg.rmse_log}</td><td>${mc.baseline_recent3_avg.mae_log}</td><td>${mc.baseline_recent3_avg.spearman_r}</td><td>${(mc.baseline_recent3_avg.median_ape*100).toFixed(1)}%</td></tr>
      <tr><td>Baseline 2: Zero-Shot / Topic Prior Guess</td><td>${mc.baseline_zero_shot_prior.rmse_log}</td><td>${mc.baseline_zero_shot_prior.mae_log}</td><td>${mc.baseline_zero_shot_prior.spearman_r}</td><td>${(mc.baseline_zero_shot_prior.median_ape*100).toFixed(1)}%</td></tr>
    </table>
    <h4>3. 80% Confidence Interval Calibration</h4>
    <p>Raw Quantile Coverage: <strong>${(ci.raw_quantile_coverage*100).toFixed(1)}%</strong> &rarr; Conformalized (CQR) Coverage: <strong>${(ci.cqr_calibrated_coverage*100).toFixed(1)}%</strong></p>
    <h4 style="margin-top:12px;">4. Portfolio Backtest on Post-Cutoff Posts (${fmtINR(bt.budget_inr)})</h4>
    <p>Our Plan (${bt.our_plan_creators} creators, ${fmtINR(bt.our_plan_spent_inr)}): <strong>${fmtCompact(bt.our_plan_actual_post_cutoff_views)} real views</strong> vs. Naive Top-Views Creators (${bt.naive_top_creators_count} creators): <strong>${fmtCompact(bt.naive_top_actual_post_cutoff_views)} real views</strong> (<strong>+${bt.lift_pct}% lift</strong>).</p>
    <h4 style="margin-top:12px;">Honest Caveats &amp; Failure Modes</h4>
    <ul style="padding-left:18px;font-size:12.5px;color:#d6dcf0;">
      ${ev.caveats.map((c) => `<li>${c}</li>`).join("")}
    </ul>
  `;
});
document.getElementById("closeEval").addEventListener("click", () => {
  document.getElementById("evalModal").classList.add("hidden");
});

// Approve modal
document.getElementById("btnApprove").addEventListener("click", () => {
  if (!currentPlan) return;
  document.getElementById("approveModal").classList.remove("hidden");
  document.getElementById("approveBody").innerHTML = `
    <p>Your spending plan for <strong>${fmtINR(currentPlan.spent_inr)}</strong> across <strong>${currentPlan.summary.creators_backed} anonymized creators</strong> (${currentPlan.summary.total_posts} posts) is locked and ready for execution.</p>
    <p style="margin-top:8px;">Expected Reach: <strong>${fmtCompact(currentPlan.summary.expected_views)}</strong> (80% band: ${fmtCompact(currentPlan.summary.expected_low_80)} – ${fmtCompact(currentPlan.summary.expected_high_80)}).</p>
    <pre style="margin-top:12px;background:#0b0d14;padding:12px;border-radius:8px;font-size:11.5px;overflow:auto;max-height:260px;">${JSON.stringify(currentPlan.selected_creators.map(c => ({creator_id: c.creator_id, topic: c.primary_topic, posts: c.recommended_posts, simulated_inr: c.allocated_inr, expected_views: c.expected_views_total, trust: c.audit_status})), null, 2)}</pre>
  `;
});
document.getElementById("closeApprove").addEventListener("click", () => {
  document.getElementById("approveModal").classList.add("hidden");
});
