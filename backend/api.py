
"""
MLPilot - FastAPI server for the React interface.

Run from the backend directory:

    python -m uvicorn api:app --reload --port 8000
"""

import json
import math
import os
import tempfile
import traceback
import uuid

from collections import Counter
from pathlib import Path

import pandas as pd

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from graph import build_graph


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

# api.py is directly inside backend/
BASE_DIR = Path(__file__).resolve().parent

# All built-in datasets are inside backend/data/
DATA_DIR = BASE_DIR / "data"

# Uploaded datasets are stored in the system temp directory
UPLOAD_DIR = Path(tempfile.gettempdir()) / "mlpilot_uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(title="MLPilot API")

# CORS CONFIGURATION
allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "MLPILOT_CORS",
        "https://mlpilot.ayaza.me,https://mlpilot-frontend.vercel.app"
    ).split(",")
    if origin.strip()
]

print("MLPilot allowed CORS origins:", allowed_origins)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# LANGGRAPH INITIALIZATION
# --------------------------------------------------

GRAPH = build_graph()


# --------------------------------------------------
# BUILT-IN DATASETS
# --------------------------------------------------

DEMOS = {
    "iris": {
        "path": DATA_DIR / "iris.csv",
        "target": "target"
    },

    "iris_messy": {
        "path": DATA_DIR / "iris_messy.csv",
        "target": "target"
    },

    "customers": {
        "path": DATA_DIR / "customers.csv",
        "target": "churn"
    },
}


# --------------------------------------------------
# REQUEST MODEL
# --------------------------------------------------

class RunRequest(BaseModel):
    target: str
    demo: str | None = None
    file_id: str | None = None


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def _num(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _describe(node: str, update: dict) -> str:

    if node == "data_upload":
        return (
            f"{update.get('rows', '?')} rows × "
            f"{update.get('columns', '?')} columns"
        )

    if node == "data_analysis":
        issues = (update.get("diagnostics") or {}).get("issues", [])
        count = len(issues)

        return (
            f"{count} quality issue(s)"
            if count
            else "No blocking issues"
        )

    if node == "data_cleaning":
        dropped = update.get("dropped_columns", [])
        return f"Dropped {len(dropped)} column(s), repaired gaps"

    if node == "problem_detection":
        return f"{str(update.get('problem_type', '?')).title()} detected"

    if node == "model_selection":
        candidates = update.get("candidate_models", {}) or {}
        return f"{len(candidates)} candidate models"

    if node == "model_experimentation":
        return f"Leader: {update.get('best_model_name', '?')}"

    if node == "tuning":
        history = update.get("tuning_history", [])

        if history:
            latest = history[-1]

            return (
                f"CV {latest.get('cv_score', 0):.4f} · "
                + ("accepted" if latest.get("accepted") else "rejected")
            )

        return "Tuning attempted"

    if node == "evaluation":
        metrics = update.get("metrics") or {}

        return ", ".join(
            f"{key} {value:.3f}"
            for key, value in metrics.items()
        )

    return ""


def _result(final: dict, counts: Counter, target: str) -> dict:

    diagnostics = final.get("diagnostics") or {}

    cv_results = {
        name: {
            "mean_score": _num(result.get("mean_score")) or 0.0,
            "scores": [
                _num(score) or 0.0
                for score in result.get("scores", [])
            ],
        }
        for name, result in (final.get("cv_results") or {}).items()
    }

    history = []

    for item in final.get("tuning_history") or []:
        if isinstance(item, dict):
            history.append({
                "cv_score": _num(item.get("cv_score")) or 0.0,
                "accepted": bool(item.get("accepted")),
            })

    return {
        "rows": int(
            final.get("rows") or diagnostics.get("n_rows") or 0
        ),

        "columns": int(
            final.get("columns") or diagnostics.get("n_columns") or 0
        ),

        "problem_type": str(final.get("problem_type", "")),
        "target": target,

        "best_model_name": str(
            final.get("best_model_name", "")
        ),

        "metrics": {
            key: _num(value) or 0.0
            for key, value in (final.get("metrics") or {}).items()
        },

        "cv_results": cv_results,
        "tuning_history": history,

        "cleaned": counts.get("data_cleaning", 0) > 0,
        "tuned": counts.get("tuning", 0) > 0,

        "dropped_columns": [
            str(column)
            for column in final.get("dropped_columns") or []
        ],

        "numerical_columns": [
            str(column)
            for column in final.get("numerical_columns") or []
        ],

        "categorical_columns": [
            str(column)
            for column in final.get("categorical_columns") or []
        ],

        "missing_cells": int(
            (diagnostics.get("missing") or {}).get(
                "total_missing_cells", 0
            ) or 0
        ),

        "issues": [
            {
                key: str(issue.get(key, ""))
                for key in ("type", "column", "severity", "detail")
            }
            for issue in diagnostics.get("issues", [])
        ],

        "insight": str(final.get("insight") or ""),
        "report": str(final.get("report") or ""),

        "mlflow_run_id": str(
            final.get("mlflow_run_id") or ""
        ),
    }


# --------------------------------------------------
# HEALTH ENDPOINT
# --------------------------------------------------

@app.get("/api/health")
def health():

    return {
        "ok": True,
        "message": "MLPilot backend is running"
    }


# --------------------------------------------------
# DATASET UPLOAD ENDPOINT
# --------------------------------------------------

@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):

    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a .csv file"
        )

    file_id = uuid.uuid4().hex

    file_path = UPLOAD_DIR / f"{file_id}.csv"

    try:
        with open(file_path, "wb") as output:
            output.write(await file.read())

        columns = list(
            pd.read_csv(file_path, nrows=0).columns
        )

    except Exception:
        file_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=400,
            detail="That file could not be read as CSV"
        )

    finally:
        await file.close()

    return {
        "file_id": file_id,
        "columns": [str(column) for column in columns]
    }


# --------------------------------------------------
# ML PIPELINE EXECUTION ENDPOINT
# --------------------------------------------------

@app.post("/api/run")
def run(req: RunRequest):

    # Select built-in dataset
    if req.demo:

        if req.demo not in DEMOS:
            raise HTTPException(
                status_code=404,
                detail="Unknown demo dataset"
            )

        demo_info = DEMOS[req.demo]

        file_path = demo_info["path"]

        if req.target != demo_info["target"]:
            raise HTTPException(
                status_code=400,
                detail=f"Expected target column: {demo_info['target']}"
            )

    # Select uploaded dataset
    elif req.file_id and req.file_id.isalnum():

        file_path = UPLOAD_DIR / f"{req.file_id}.csv"

        if not file_path.is_file():
            raise HTTPException(
                status_code=404,
                detail="Uploaded dataset not found"
            )

    else:
        raise HTTPException(
            status_code=400,
            detail="Choose a demo or upload a file"
        )

    if not file_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Dataset file not found: {file_path.name}"
        )

    # Validate target column before running the graph
    try:
        columns = pd.read_csv(file_path, nrows=0).columns

        if req.target not in columns:
            raise HTTPException(
                status_code=400,
                detail=f"Target column '{req.target}' not found"
            )

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Could not read dataset"
        )

    # --------------------------------------------------
    # STREAM LANGGRAPH EXECUTION
    # --------------------------------------------------

    def stream():

        updates = {}
        counts = Counter()

        try:

            for chunk in GRAPH.stream(
                {
                    "file_path": str(file_path),
                    "target_column": req.target
                },
                config={"recursion_limit": 50},
            ):

                for node, update in chunk.items():

                    counts[node] += 1

                    updates[node] = update or {}

                    event = {
                        "node": node,
                        "detail": _describe(node, update or {}),
                        "pass": counts[node]
                    }

                    print(
                        f"[MLPilot] {node}: {event['detail']}",
                        flush=True
                    )

                    yield json.dumps(
                        {
                            "type": "event",
                            "event": event
                        },
                        default=str
                    ) + "\n"

            # Combine final graph updates
            final = {}

            for update in updates.values():
                final.update(update)

            print(
                f"[MLPilot] Pipeline completed: {dict(counts)}",
                flush=True
            )

            yield json.dumps(
                {
                    "type": "result",
                    "result": _result(
                        final,
                        counts,
                        req.target
                    )
                },
                default=str
            ) + "\n"

        except Exception as exc:

            traceback.print_exc()

            yield json.dumps(
                {
                    "type": "error",
                    "message": f"{type(exc).__name__}: {exc}"
                }
            ) + "\n"

    return StreamingResponse(
        stream(),
        media_type="application/x-ndjson"
    )
