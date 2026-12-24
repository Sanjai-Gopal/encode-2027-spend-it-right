"""
FastAPI backend for Spend It Right — AI-Native Creator Campaign Co-Pilot.
"""
import json
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.config import EVAL_RESULTS_PATH, WEB_DIR
from src.agents.planner import CampaignCopilot

app = FastAPI(title="Spend It Right — AI Campaign Co-Pilot", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

copilot = CampaignCopilot()


class GoalRequest(BaseModel):
    goal: str
    budget_override: Optional[int] = None


class RefineRequest(BaseModel):
    current_plan: dict
    message: str


@app.get("/api/health")
def health():
    return {"status": "ok", "creators_indexed": len(copilot.creators_pred)}


@app.post("/api/plan")
def create_plan(req: GoalRequest):
    if not req.goal.strip():
        raise HTTPException(status_code=400, detail="Goal text cannot be empty.")
    plan = copilot.build_plan(req.goal, budget_override=req.budget_override)
    return {"plan": plan}


@app.post("/api/refine")
def refine_plan(req: RefineRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Refinement message cannot be empty.")
    return copilot.refine_plan(req.current_plan, req.message)


@app.get("/api/eval")
def get_eval():
    if not EVAL_RESULTS_PATH.exists():
        raise HTTPException(status_code=404, detail="Evaluation results not found.")
    with open(EVAL_RESULTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/trends")
def get_trends():
    return {"trends": copilot.trend_scout.get_all_forecasts()}


# Serve static frontend
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(str(WEB_DIR / "index.html"))
