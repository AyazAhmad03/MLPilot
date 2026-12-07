
"""
MLPilot - FastAPI server for the React interface.

Run from the backend directory:

    pip install fastapi "uvicorn[standard]" python-multipart
    uvicorn api:app --reload --port 8000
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

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"

UPLOAD_DIR = Path(tempfile.gettempdir()) / "mlpilot_uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(title="MLPilot API")


# FRONTEND CORS CONFIGURATION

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
# UPLOAD DIRECTORY
# --------------------------------------------------

DEMOS = {
    "iris": ("iris.csv", "target"),
    "iris_messy": ("iris_messy.csv", "target"),
    "customers": ("customers.csv", "churn"),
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

def _num(v):
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _describe(node: str, u: dict) -> str:

    if node == "data_upload":
        return (
            f"{u.get('rows', '?')} rows × "
            f"{u.get('columns', '?')} columns"
        )

    if node == "data_analysis":
        n = len(
            (u.get("diagnostics") or {}).get("issues", [])
        )
        return f"{n} quality issue(s)" if n else "No blocking issues"

    if node == "data_cleaning":
        return (
            f"Dropped {len(u.get('dropped_columns', []))} "
            f"column(s), repaired gaps"
        )

    if node == "problem_detection":
        return f"{str(u.get('problem_type', '?')).title()} detected"

    if node == "model_selection":
        return (
            f"{len(u.get('candidate_models', {}) or {})} "
            f"candidate models"
        )

    if node == "model_experimentation":
        return f"Leader: {u.get('best_model_name', '?')}"

    if node == "tuning":
        h = u.get("tuning_history", [])

        if h:
            return (
                f"CV {h[-1].get('cv_score', 0):.4f} · "
                + (
                    "accepted"
                    if h[-1].get("accepted")
                    else "rejected"
                )
            )

        return "Tuning attempted"

    if node == "evaluation":
        return ", ".join(
            f"{k} {v:.3f}"
            for k, v in (u.get("metrics") or {}).items()
        )

    return ""


def _first(d: dict, *keys):
    for k in keys:
        if d.get(k) is not None:
            return d.get(k)
    return None


def _length(v):
    try:
        return int(len(v))
    except Exception:
        return None


def _plain(v, depth=0):
    """Turns numpy / pandas values into JSON-friendly ones."""

    if depth > 4:
        return str(v)

    if isinstance(v, dict):
        return {
            str(k): _plain(x, depth + 1)
            for k, x in list(v.items())[:40]
        }

    if isinstance(v, (list, tuple)):
        return [
            _plain(x, depth + 1)
            for x in list(v)[:40]
        ]

    if hasattr(v, "tolist"):
        return _plain(v.tolist(), depth + 1)

    if isinstance(v, (int, float)):
        return _num(v)

    return (
        v
        if isinstance(v, (str, bool)) or v is None
        else str(v)
    )


def _confusion(final: dict):

    cm = _first(final, "confusion_matrix")

    if cm is not None:
        return _plain(cm)

    model = _first(
        final,
        "best_model",
        "trained_model",
        "model"
    )

    X = _first(final, "X_test")
    y = _first(final, "y_test")

    if (
        model is None
        or X is None
        or y is None
        or final.get("problem_type") != "classification"
    ):
        return None

    try:
        from sklearn.metrics import confusion_matrix

        return _plain(
            confusion_matrix(y, model.predict(X))
        )

    except Exception:
        return None


def _mlflow_runs():

    try:
        import mlflow

        df = mlflow.search_runs(
            search_all_experiments=True,
            max_results=5
        )

        keep = [
            c for c in df.columns
            if c in ("run_id", "status", "start_time")
            or c.startswith("metrics.")
        ]

        df = df[keep].copy()

        if "start_time" in df:
            df["start_time"] = df["start_time"].astype(str)

        return json.loads(
            df.to_json(orient="records")
        )

    except Exception:
        return []


def _extras(final: dict, file_path: str) -> dict:

    diag = final.get("diagnostics") or {}
    issues = diag.get("issues", []) or []

    sev = Counter(
        str(i.get("severity", "")).lower()
        for i in issues
    )

    pairs = []

    for i in issues:
        if i.get("type") == "high_correlation":

            cols = (
                i.get("columns")
                or str(i.get("column", "")).split("|")
            )

            pairs.append({
                "columns": [str(c) for c in cols],
                "detail": str(i.get("detail", ""))
            })

    try:
        prev = pd.read_csv(file_path, nrows=10)

        preview = {
            "columns": [str(c) for c in prev.columns],
            "rows": json.loads(
                prev.to_json(orient="values")
            )
        }

    except Exception:
        preview = None

    return {
        "severity": {
            k: sev.get(k, 0)
            for k in ("high", "medium", "low")
        },

        "correlated_pairs": pairs,

        "target_profile": _plain(
            diag.get("target")
            or diag.get("target_profile")
            or {}
        ),

        "train_rows": _length(
            _first(final, "X_train")
        ),

        "test_rows": _length(
            _first(final, "X_test")
        ),

        "preview": preview,

        "confusion_matrix": _confusion(final),

        "best_params": _plain(
            _first(final, "best_params", "tuned_params")
            or {}
        ),

        "mlflow_runs": _mlflow_runs(),
    }


# --------------------------------------------------
# FINAL RESULT FORMATTER
# --------------------------------------------------

def _result(final: dict, counts: Counter, target: str) -> dict:

    diag = final.get("diagnostics") or {}

    cv = {
        name: {
            "mean_score": _num(r.get("mean_score")) or 0.0,

            "scores": [
                _num(s) or 0.0
                for s in r.get("scores", [])
            ],
        }

        for name, r in (
            final.get("cv_results") or {}
        ).items()
    }

    history = []

    for h in final.get("tuning_history") or []:

        if isinstance(h, dict):

            history.append({
                "cv_score": _num(h.get("cv_score")) or 0.0,
                "accepted": bool(h.get("accepted")),
            })

    return {

        "rows": int(
            final.get("rows")
            or diag.get("n_rows")
            or 0
        ),

        "columns": int(
            final.get("columns")
            or diag.get("n_columns")
            or 0
        ),

        "problem_type": str(
            final.get("problem_type", "")
        ),

        "target": target,

        "best_model_name": str(
            final.get("best_model_name", "")
        ),

        "metrics": {
            k: _num(v) or 0.0
            for k, v in (final.get("metrics") or {}).items()
        },

        "cv_results": cv,

        "tuning_history": history,

        "cleaned": counts.get("data_cleaning", 0) > 0,

        "tuned": counts.get("tuning", 0) > 0,

        "dropped_columns": [
            str(c)
            for c in final.get("dropped_columns") or []
        ],

        "numerical_columns": [
            str(c)
            for c in final.get("numerical_columns") or []
        ],

        "categorical_columns": [
            str(c)
            for c in final.get("categorical_columns") or []
        ],

        "missing_cells": int(
            (diag.get("missing") or {}).get(
                "total_missing_cells", 0
            ) or 0
        ),

        "issues": [
            {
                k: str(i.get(k, ""))
                for k in (
                    "type",
                    "column",
                    "severity",
                    "detail"
                )
            }
            for i in diag.get("issues", [])
        ],

        "insight": str(
            final.get("insight") or ""
        ),

        "report": str(
            final.get("report") or ""
        ),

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
        "columns": [
            str(column)
            for column in columns
        ]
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
                detail="Unknown demo"
            )

        filename, expected_target = DEMOS[req.demo]

        file_path = DATA_DIR / filename

        if req.target != expected_target:
            raise HTTPException(
                status_code=400,
                detail=f"Expected target column: {expected_target}"
            )

    # Select uploaded dataset

    elif req.file_id and req.file_id.isalnum():

        file_path = UPLOAD_DIR / f"{req.file_id}.csv"

        if not file_path.is_file():
            raise HTTPException(
                status_code=404,
                detail="Upload not found"
            )

    else:

        raise HTTPException(
            status_code=400,
            detail="Choose a demo or upload a file"
        )

    if not file_path.is_file():

        raise HTTPException(
            status_code=404,
            detail="Dataset file not found"
        )

    # Validate target column

    try:

        columns = pd.read_csv(
            file_path,
            nrows=0
        ).columns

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
                        "detail": _describe(
                            node,
                            update or {}
                        ),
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

            if not counts:
                print(
                    "[MLPilot] The graph produced no steps",
                    flush=True
                )

            print(
                f"[MLPilot] Pipeline completed: {dict(counts)}",
                flush=True
            )

            result = {
                **_result(final, counts, req.target),
                **_extras(final, str(file_path))
            }

            yield json.dumps(
                {
                    "type": "result",
                    "result": result
                },
                default=str
            ) + "\n"

        except Exception as exc:

            traceback.print_exc()

            msg = (
                f"{type(exc).__name__}: {exc}"
                or "Pipeline failed"
            )

            yield json.dumps(
                {
                    "type": "error",
                    "message": msg
                }
            ) + "\n"

    return StreamingResponse(
        stream(),
        media_type="application/x-ndjson"
    )
