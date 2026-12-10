"""GitRepoRecoBERTopic : registry of topic models (BERTopic + kNN baseline), remote training, metrics and recommendations.

Reads: open (PUBLIC_READ=true) or analyzer accounts; actions (train, activate, hide a topic, cancel...): admin.
"""
import contextlib
import json
import logging
import math
import re
from typing import Literal

import numpy as np
import psycopg2
from fastapi import Depends, FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import auth, config, db, evaluation, params as params_mod
from .jobs import JobManager
from .serving import recommend as rec
from .serving import runtime

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s — %(message)s")
LOGIN_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,38}$")
MAX_PENDING_TRAININGS = 3


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.jobs = JobManager()
    app.state.jobs.start()
    yield
    app.state.jobs.stop()
    db.close_pool()


app = FastAPI(title="GitRepoReco Topics", version=config.APP_VERSION, lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_methods=["GET", "POST", "PATCH", "DELETE"],
                   allow_headers=["Authorization", "Content-Type"], max_age=600)


@app.exception_handler(psycopg2.OperationalError)
async def _db_down(_, exc):
    return JSONResponse({"detail": "Database unreachable."}, status_code=503)


@app.exception_handler(psycopg2.errors.UndefinedTable)
async def _schema_missing(_, exc):
    return JSONResponse({"detail": "Schema `topics` missing: redeploy GitRepoSetup (06_schema_topics.sql)."}, status_code=503)


@app.exception_handler(psycopg2.errors.InsufficientPrivilege)
async def _no_privilege(_, exc):
    return JSONResponse({"detail": "Insufficient database privileges: check the github_topics role."}, status_code=503)


# ------------------------------------------------------------------------------------------------------------------------
# utilities
# ------------------------------------------------------------------------------------------------------------------------
def _rows(cur) -> list[dict]:
    cols = [d[0] for d in cur.description]
    return [_json(dict(zip(cols, r))) for r in cur.fetchall()]


def _json(d: dict) -> dict:
    for k, v in d.items():
        if hasattr(v, "isoformat"):
            d[k] = v.isoformat()
    return d


MODEL_COLS = ("id, name, algorithm, status, params, metrics, n_topics, n_fit_repos, embedding_model, data_fingerprint, notes, created_by, "
              "created_at, finished_at, activated_at, activated_by")
JOB_COLS = "id, kind, model_id, status, params, progress, step, message, requested_by, requested_at, started_at, finished_at"


def _get_model(cur, model_id: int) -> dict:
    cur.execute(f"SELECT {MODEL_COLS} FROM topics.model_versions WHERE id = %s", (model_id,))
    rows = _rows(cur)
    if not rows:
        raise HTTPException(404, f"Model {model_id} not found.")
    return rows[0]


def _validation_error(e: ValidationError) -> HTTPException:
    return HTTPException(422, json.loads(e.json(include_url=False, include_context=False)))


def _manager_running(app_) -> bool:
    return bool(getattr(app_.state, "jobs", None) and app_.state.jobs.enabled)


def _enqueue(cur, kind: str, model_id: int, params: dict, user: str) -> dict:
    cur.execute(f"INSERT INTO topics.jobs (kind, model_id, params, requested_by) VALUES (%s, %s, %s::jsonb, %s) RETURNING {JOB_COLS}",
                (kind, model_id, json.dumps(params), user[:32]))
    return _rows(cur)[0]


# ------------------------------------------------------------------------------------------------------------------------
# service
# ------------------------------------------------------------------------------------------------------------------------
@app.get("/")
def root() -> dict:
    return {"service": "GitRepoReco Topics", "version": config.APP_VERSION, "docs": "/docs"}


@app.get("/version")
def version() -> dict:
    return {"version": config.APP_VERSION}


@app.get("/health")
def health() -> dict:
    try:
        with db.conn_ctx() as conn, conn.cursor() as cur:
            cur.execute("SELECT id, name FROM topics.model_versions WHERE status = 'active'")
            active = cur.fetchone()
            cur.execute("SELECT id, kind, progress FROM topics.jobs WHERE status = 'running' LIMIT 1")
            running = cur.fetchone()
    except psycopg2.Error as e:
        raise HTTPException(503, f"Database: {type(e).__name__}") from None
    return {"status": "ok", "database": "ok", "job_manager": "active" if _manager_running(app) else "inactive",
            "active_model": {"id": active[0], "name": active[1]} if active else None,
            "running_job": {"id": running[0], "kind": running[1], "progress": running[2]} if running else None}


@app.get("/params")
def params_schema(_=Depends(auth.read_access)) -> dict:
    """Training hyperparameters (defaults, bounds, descriptions): everything needed to build the website form."""
    return {"train": params_mod.schema(), "recommend": {"k_max": config.MAX_K, "relation_weights": config.RELATION_WEIGHTS,
                                                        "top_k_topics_stored": config.TOP_K_TOPICS}}


# ------------------------------------------------------------------------------------------------------------------------
# models
# ------------------------------------------------------------------------------------------------------------------------
class ModelCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=80)
    algorithm: Literal["bertopic", "knn_embedding"] = "bertopic"
    params: dict = Field(default_factory=dict, description="Hyperparameters to change (the others: defaults, or those of from_model_id).")
    from_model_id: int | None = Field(None, description="Start again from the hyperparameters of an existing version.")
    notes: str | None = Field(None, max_length=2000)


class ModelPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str | None = Field(None, min_length=1, max_length=80)
    notes: str | None = Field(None, max_length=2000)


@app.get("/models")
def list_models(status: str | None = None, algorithm: str | None = None, _=Depends(auth.read_access)) -> list[dict]:
    with db.conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(f"SELECT {MODEL_COLS} FROM topics.model_versions WHERE (%s::text IS NULL OR status = %s) AND (%s::text IS NULL OR algorithm = %s) "
                    "ORDER BY id DESC", (status, status, algorithm, algorithm))
        return _rows(cur)


@app.post("/models", status_code=202)
def create_model(body: ModelCreate, user: dict = Depends(auth.require_admin)) -> dict:
    """Creates a version. BERTopic: queues a training run (the training process starts as soon as the server is free)."""
    with db.conn_ctx() as conn, conn.cursor() as cur:
        if body.algorithm == "knn_embedding":
            cur.execute(f"INSERT INTO topics.model_versions (name, algorithm, status, params, notes, created_by, finished_at) "
                        f"VALUES (%s, 'knn_embedding', 'candidate', '{{}}'::jsonb, %s, %s, now()) RETURNING {MODEL_COLS}",
                        (body.name, body.notes, user["username"][:32]))
            return {"model": _rows(cur)[0], "job": None}
        base = {}
        if body.from_model_id is not None:
            src = _get_model(cur, body.from_model_id)
            if src["algorithm"] != "bertopic":
                raise HTTPException(422, "from_model_id must be a BERTopic version.")
            base = src["params"]
        try:
            p = params_mod.TrainParams(**{**base, **body.params})
        except ValidationError as e:
            raise _validation_error(e) from None
        cur.execute("SELECT count(*) FROM topics.jobs WHERE kind = 'train' AND status IN ('queued', 'running')")
        if cur.fetchone()[0] >= MAX_PENDING_TRAININGS:
            raise HTTPException(409, f"Already {MAX_PENDING_TRAININGS} trainings queued or running.")
        cur.execute(f"INSERT INTO topics.model_versions (name, algorithm, status, params, notes, created_by) VALUES (%s, 'bertopic', 'training', %s::jsonb, %s, %s) "
                    f"RETURNING {MODEL_COLS}", (body.name, json.dumps(p.model_dump()), body.notes, user["username"][:32]))
        model = _rows(cur)[0]
        job = _enqueue(cur, "train", model["id"], {}, user["username"])
    return {"model": model, "job": job, "warning": None if _manager_running(app) else "Job manager inactive: the training will not start."}


@app.get("/models/{model_id}")
def get_model(model_id: int, _=Depends(auth.read_access)) -> dict:
    with db.conn_ctx() as conn, conn.cursor() as cur:
        model = _get_model(cur, model_id)
        cur.execute("SELECT count(*) FROM topics.repo_assignments WHERE model_id = %s", (model_id,))
        model["n_assigned_repos"] = cur.fetchone()[0]
        cur.execute("SELECT count(*) FROM topics.topics WHERE model_id = %s AND hidden", (model_id,))
        model["n_hidden_topics"] = cur.fetchone()[0]
        cur.execute("SELECT id, kind, model_id, params, metrics, created_at FROM topics.evaluations WHERE model_id = %s "
                    "ORDER BY created_at DESC LIMIT 1", (model_id,))
        ev = _rows(cur)
        model["latest_evaluation"] = ev[0] if ev else None
        cur.execute(f"SELECT {JOB_COLS} FROM topics.jobs WHERE model_id = %s ORDER BY id DESC LIMIT 5", (model_id,))
        model["jobs"] = _rows(cur)
    return model


@app.patch("/models/{model_id}")
def patch_model(model_id: int, body: ModelPatch, _=Depends(auth.require_admin)) -> dict:
    with db.conn_ctx() as conn, conn.cursor() as cur:
        _get_model(cur, model_id)
        cur.execute("UPDATE topics.model_versions SET name = COALESCE(%s, name), notes = COALESCE(%s, notes) WHERE id = %s", (body.name, body.notes, model_id))
        return _get_model(cur, model_id)


@app.post("/models/{model_id}/activate")
def activate_model(model_id: int, user: dict = Depends(auth.require_admin)) -> dict:
    """Puts this version into service (the previous one becomes "archived"). Only one active version at a time."""
    with db.conn_ctx() as conn, conn.cursor() as cur:
        m = _get_model(cur, model_id)
        if m["status"] == "active":
            return m
        if m["status"] not in ("candidate", "archived"):
            raise HTTPException(409, f"A version with status '{m['status']}' cannot be activated.")
        if m["algorithm"] == "bertopic":
            cur.execute("SELECT count(*) FROM topics.repo_assignments WHERE model_id = %s", (model_id,))
            if cur.fetchone()[0] == 0:
                raise HTTPException(409, "No repo is assigned to this version: run the assignment before activating it.")
        cur.execute("UPDATE topics.model_versions SET status = 'archived' WHERE status = 'active'")
        cur.execute("UPDATE topics.model_versions SET status = 'active', activated_at = now(), activated_by = %s WHERE id = %s", (user["username"][:32], model_id))
        out = _get_model(cur, model_id)
    runtime.invalidate()
    return out


@app.post("/models/{model_id}/archive")
def archive_model(model_id: int, _=Depends(auth.require_admin)) -> dict:
    with db.conn_ctx() as conn, conn.cursor() as cur:
        m = _get_model(cur, model_id)
        if m["status"] not in ("candidate", "active"):
            raise HTTPException(409, f"A version with status '{m['status']}' cannot be archived.")
        cur.execute("UPDATE topics.model_versions SET status = 'archived' WHERE id = %s", (model_id,))
        out = _get_model(cur, model_id)
    runtime.invalidate(model_id)
    return out


@app.delete("/models/{model_id}", status_code=204)
def delete_model(model_id: int, _=Depends(auth.require_admin)) -> Response:
    with db.conn_ctx() as conn, conn.cursor() as cur:
        m = _get_model(cur, model_id)
        if m["status"] == "active":
            raise HTTPException(409, "Cannot delete the active version: activate another one first.")
        cur.execute("SELECT 1 FROM topics.jobs WHERE model_id = %s AND status IN ('queued', 'running')", (model_id,))
        if cur.fetchone():
            raise HTTPException(409, "A job is running on this version: cancel it first.")
        cur.execute("DELETE FROM topics.model_versions WHERE id = %s", (model_id,))
    runtime.invalidate(model_id)
    return Response(status_code=204)


class AssignBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["missing", "all"] = "missing"


@app.post("/models/{model_id}/assign", status_code=202)
def assign_model(model_id: int, body: AssignBody | None = None, user: dict = Depends(auth.require_admin)) -> dict:
    """Assigns repos to the model: "missing" = those that arrived since; "all" = recompute everything."""
    body = body or AssignBody()
    with db.conn_ctx() as conn, conn.cursor() as cur:
        m = _get_model(cur, model_id)
        if m["algorithm"] != "bertopic" or m["status"] in ("training", "failed"):
            raise HTTPException(409, "Assignment is only possible on a trained BERTopic version.")
        cur.execute("SELECT 1 FROM topics.jobs WHERE model_id = %s AND kind = 'assign' AND status IN ('queued', 'running')", (model_id,))
        if cur.fetchone():
            raise HTTPException(409, "An assignment is already queued or running for this version.")
        return _enqueue(cur, "assign", model_id, {"mode": body.mode}, user["username"])


class EvaluateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mask_frac: float = Field(0.25, gt=0.05, le=0.5)
    min_repos: int = Field(8, ge=4, le=200)
    seed: int = Field(42, ge=0)
    max_profiles: int = Field(200, ge=1, le=1000)


@app.post("/models/{model_id}/evaluate", status_code=202)
def evaluate_model(model_id: int, body: EvaluateBody | None = None, user: dict = Depends(auth.require_admin)) -> dict:
    body = body or EvaluateBody()
    with db.conn_ctx() as conn, conn.cursor() as cur:
        m = _get_model(cur, model_id)
        if m["status"] in ("training", "failed"):
            raise HTTPException(409, "Evaluation is only possible on a finished version.")
        return _enqueue(cur, "evaluate", model_id, body.model_dump(), user["username"])


@app.get("/models/{model_id}/evaluations")
def model_evaluations(model_id: int, limit: int = Query(20, ge=1, le=100), _=Depends(auth.read_access)) -> list[dict]:
    with db.conn_ctx() as conn, conn.cursor() as cur:
        _get_model(cur, model_id)
        cur.execute("SELECT id, model_id, job_id, kind, params, metrics, created_at FROM topics.evaluations WHERE model_id = %s "
                    "ORDER BY created_at DESC LIMIT %s", (model_id, limit))
        return _rows(cur)


# --- topics of a version -----------------------------------------------------------------------------------------------
@app.get("/models/{model_id}/topics")
def list_topics(model_id: int, q: str | None = Query(None, max_length=80), hidden: bool | None = None,
                sort: Literal["size", "id"] = "size", limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0),
                _=Depends(auth.read_access)) -> dict:
    with db.conn_ctx() as conn, conn.cursor() as cur:
        _get_model(cur, model_id)
        like = f"%{q}%" if q else None
        where = "model_id = %s AND (%s::boolean IS NULL OR hidden = %s) AND (%s::text IS NULL OR array_to_string(words, ' ') ILIKE %s OR label ILIKE %s)"
        args = [model_id, hidden, hidden, like, like, like]
        cur.execute(f"SELECT count(*) FROM topics.topics WHERE {where}", args)
        total = cur.fetchone()[0]
        order = "size DESC, topic_id" if sort == "size" else "topic_id"
        cur.execute(f"SELECT topic_id, size, words, label, hidden FROM topics.topics WHERE {where} ORDER BY {order} LIMIT %s OFFSET %s", args + [limit, offset])
        return {"total": total, "items": _rows(cur)}


@app.get("/models/{model_id}/topics/{topic_id}")
def get_topic(model_id: int, topic_id: int, sample: int = Query(10, ge=0, le=50), _=Depends(auth.read_access)) -> dict:
    """A topic and its most representative repos: enough to decide whether to hide it (spam, boilerplate...)."""
    with db.conn_ctx() as conn, conn.cursor() as cur:
        cur.execute("SELECT topic_id, size, words, label, hidden FROM topics.topics WHERE model_id = %s AND topic_id = %s", (model_id, topic_id))
        rows = _rows(cur)
        if not rows:
            raise HTTPException(404, "Topic not found.")
        topic = rows[0]
        cur.execute("SELECT count(*) FROM topics.repo_assignments WHERE model_id = %s AND top_topic = %s", (model_id, topic_id))
        topic["n_assigned_repos"] = cur.fetchone()[0]
        cur.execute(f"SELECT {rec.REPO_COLS}, rt.prob FROM topics.repo_topics rt JOIN github.repositories r ON r.id = rt.repository_id "
                    "WHERE rt.model_id = %s AND rt.topic_id = %s ORDER BY rt.prob DESC, r.stars DESC LIMIT %s", (model_id, topic_id, sample))
        topic["sample_repos"] = _rows(cur)
        return topic


class TopicUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    topic_id: int
    hidden: bool | None = None
    label: str | None = Field(None, max_length=120, description="Hand-picked name; empty string = go back to the words.")


class TopicsPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    updates: list[TopicUpdate] = Field(min_length=1, max_length=1000)


@app.patch("/models/{model_id}/topics")
def patch_topics(model_id: int, body: TopicsPatch, _=Depends(auth.require_admin)) -> dict:
    """Hides / unhides topics (never proposed afterwards) and/or renames them. Immediate effect, no retraining."""
    n = 0
    with db.conn_ctx() as conn, conn.cursor() as cur:
        _get_model(cur, model_id)
        for u in body.updates:
            sets, args = [], []
            if u.hidden is not None:
                sets.append("hidden = %s"); args.append(u.hidden)
            if u.label is not None:
                sets.append("label = NULLIF(%s, '')"); args.append(u.label.strip())
            if not sets:
                continue
            cur.execute(f"UPDATE topics.topics SET {', '.join(sets)} WHERE model_id = %s AND topic_id = %s", args + [model_id, u.topic_id])
            n += cur.rowcount
    runtime.invalidate(model_id)
    return {"updated": n}


# --- comparison of two versions ---------------------------------------------------------------------------------------
def _nmi(M: np.ndarray) -> float:
    n = M.sum()
    if n == 0:
        return 0.0
    pij = M / n
    pi, pj = pij.sum(1, keepdims=True), pij.sum(0, keepdims=True)
    nz = pij > 0
    mi = float((pij[nz] * np.log(pij[nz] / (pi @ pj)[nz])).sum())
    hi = float(-(pi[pi > 0] * np.log(pi[pi > 0])).sum())
    hj = float(-(pj[pj > 0] * np.log(pj[pj > 0])).sum())
    return mi / ((hi + hj) / 2) if hi + hj > 0 else 1.0


@app.get("/models/{model_a}/compare/{model_b}")
def compare_models(model_a: int, model_b: int, top: int = Query(15, ge=1, le=100), _=Depends(auth.read_access)) -> dict:
    """Difference between two BERTopic versions on the repos assigned to both: agreement (NMI), topics that appeared and disappeared."""
    with db.conn_ctx() as conn, conn.cursor() as cur:
        ma, mb = _get_model(cur, model_a), _get_model(cur, model_b)
        if ma["algorithm"] != "bertopic" or mb["algorithm"] != "bertopic":
            raise HTTPException(422, "Comparison is only possible between BERTopic versions.")
        cur.execute("SELECT x.top_topic, y.top_topic, count(*) FROM topics.repo_assignments x JOIN topics.repo_assignments y USING (repository_id) "
                    "WHERE x.model_id = %s AND y.model_id = %s GROUP BY 1, 2", (model_a, model_b))
        cells = cur.fetchall()
        words = {}
        for mid in (model_a, model_b):
            cur.execute("SELECT topic_id, words FROM topics.topics WHERE model_id = %s", (mid,))
            words[mid] = {t: w[:6] for t, w in cur.fetchall()}
    if not cells:
        return {"n_common_repos": 0, "message": "No repo is assigned to both versions."}
    ia = {t: i for i, t in enumerate(sorted({c[0] for c in cells}))}
    ib = {t: i for i, t in enumerate(sorted({c[1] for c in cells}))}
    M = np.zeros((len(ia), len(ib)))
    for a, b, n in cells:
        M[ia[a], ib[b]] = n
    ra, rb = np.array(list(ia)), np.array(list(ib))
    share_a, share_b = M.max(1) / M.sum(1), M.max(0) / M.sum(0)
    best_b, best_a = rb[M.argmax(1)], ra[M.argmax(0)]
    gone = [i for i in np.argsort(-M.sum(1)) if share_a[i] < 0.5][:top]
    new = [j for j in np.argsort(-M.sum(0)) if share_b[j] < 0.5][:top]
    return {
        "n_common_repos": int(M.sum()), "nmi": round(_nmi(M), 4),
        "agreement_a_in_b": round(float(M.max(1).sum() / M.sum()), 4),      # share of A's repos that stay grouped in a single topic of B
        "agreement_b_in_a": round(float(M.max(0).sum() / M.sum()), 4),
        "topics_a_without_match": int((share_a < 0.5).sum()), "topics_b_without_match": int((share_b < 0.5).sum()),
        "disappeared": [{"topic_id": int(ra[i]), "size": int(M[i].sum()), "words": words[model_a].get(int(ra[i]), []), "best_match_share": round(float(share_a[i]), 3)} for i in gone],
        "appeared": [{"topic_id": int(rb[j]), "size": int(M[:, j].sum()), "words": words[model_b].get(int(rb[j]), []), "best_match_share": round(float(share_b[j]), 3)} for j in new],
        "a_to_b_examples": [{"a": int(ra[i]), "b": int(best_b[i]), "share": round(float(share_a[i]), 3)} for i in np.argsort(-M.sum(1))[:top]],
    }


# ------------------------------------------------------------------------------------------------------------------------
# jobs
# ------------------------------------------------------------------------------------------------------------------------
@app.get("/jobs")
def list_jobs(status: str | None = None, kind: str | None = None, model_id: int | None = None, limit: int = Query(30, ge=1, le=200),
              _=Depends(auth.read_access)) -> list[dict]:
    with db.conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(f"SELECT {JOB_COLS} FROM topics.jobs WHERE (%s::text IS NULL OR status = %s) AND (%s::text IS NULL OR kind = %s) "
                    "AND (%s::bigint IS NULL OR model_id = %s) ORDER BY id DESC LIMIT %s", (status, status, kind, kind, model_id, model_id, limit))
        return _rows(cur)


@app.get("/jobs/{job_id}")
def get_job(job_id: int, events: int = Query(50, ge=0, le=500), _=Depends(auth.read_access)) -> dict:
    with db.conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(f"SELECT {JOB_COLS} FROM topics.jobs WHERE id = %s", (job_id,))
        rows = _rows(cur)
        if not rows:
            raise HTTPException(404, "Job not found.")
        job = rows[0]
        cur.execute("SELECT id, at, level, message FROM (SELECT id, at, level, message FROM topics.job_events WHERE job_id = %s ORDER BY id DESC LIMIT %s) t ORDER BY id",
                    (job_id, events))
        job["events"] = _rows(cur)
        return job


@app.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: int, _=Depends(auth.require_admin)) -> dict:
    """Queued: cancelled immediately. Running: the manager stops the process within the next few seconds."""
    with db.conn_ctx() as conn, conn.cursor() as cur:
        cur.execute("UPDATE topics.jobs SET status = 'cancelled', finished_at = now(), message = 'Cancelled' WHERE id = %s AND status IN ('queued', 'running') "
                    "RETURNING kind, model_id, started_at", (job_id,))
        row = cur.fetchone()
        if row is None:
            cur.execute("SELECT status FROM topics.jobs WHERE id = %s", (job_id,))
            r = cur.fetchone()
            raise HTTPException(404 if r is None else 409, "Job not found." if r is None else f"Job already {r[0]}.")
        kind, model_id, started = row
        if kind == "train" and started is None:                          # never started: the version is closed right away
            cur.execute("UPDATE topics.model_versions SET status = 'failed', finished_at = now(), notes = COALESCE(notes || E'\\n', '') || 'Training cancelled.' "
                        "WHERE id = %s AND status = 'training'", (model_id,))
        cur.execute(f"SELECT {JOB_COLS} FROM topics.jobs WHERE id = %s", (job_id,))
        return _rows(cur)[0]


# ------------------------------------------------------------------------------------------------------------------------
# recommendations
# ------------------------------------------------------------------------------------------------------------------------
def _resolve_model(conn, model_id: int | None):
    mid = model_id if model_id is not None else runtime.active_model_id(conn)
    if mid is None:
        raise HTTPException(404, "No active model version.")
    try:
        return runtime.get_runtime(conn, mid)
    except LookupError as e:
        raise HTTPException(404, str(e)) from None
    except ValueError as e:
        raise HTTPException(409, str(e)) from None


def _log_prediction(conn, rt, login, n_repos, k, latency_ms) -> None:
    try:
        with conn.cursor() as cur:
            cur.execute("INSERT INTO topics.prediction_log (model_id, login, n_profile_repos, k, latency_ms) VALUES (%s, %s, %s, %s, %s)",
                        (rt.model_id, login, n_repos, k, latency_ms))
        conn.commit()
    except psycopg2.Error:
        conn.rollback()


def _payload(rt, prof, res, login) -> dict:
    return {"login": login, "model": {"id": rt.model_id, "name": rt.name, "algorithm": rt.algorithm},
            "profile": {"n_repos": prof.n_total, "n_pending_embeddings": prof.n_pending,
                        **{"n_used": len(prof.ids), **res.get("quality", {})}},
            "interests": res["interests"], "profile_confidence": res.get("profile_confidence"), "items": res["items"], "latency_ms": res["latency_ms"]}


@app.get("/recommendations/{login}")
def recommendations(login: str, k: int = Query(15, ge=1, le=config.MAX_K), n_topics: int = Query(4, ge=1, le=8), min_p: float = Query(0.3, ge=0.0, le=1.0),
                    model_id: int | None = None, explain: bool = True,
                    quality: bool = Query(True, description="Rely only on profile repos with a usable README, and recommend only such repos."),
                    _=Depends(auth.read_access)) -> dict:
    """Repos recommended to an already ingested GitHub user (profiles.*), according to the active version (or `model_id`)."""
    login = login.strip().lower()
    if not LOGIN_RE.match(login):
        raise HTTPException(422, "Invalid GitHub login.")
    with db.conn_ctx() as conn:
        rt = _resolve_model(conn, model_id)
        try:
            prof = rec.fetch_profile(conn, login)
        except rec.ProfileNotFound:
            raise HTTPException(404, f"Unknown profile '{login}': request its synchronization (analyzer, POST /profiles).") from None
        except rec.ProfileNotReady as e:
            raise HTTPException(409, {"message": "Profile awaiting vectorization: try again in a few minutes.", **e.info}) from None
        res = rec.recommend(conn, rt, prof, k, n_topics=n_topics, min_p=min_p, owner=login, explain=explain, quality=quality)
        _log_prediction(conn, rt, login, res.get("quality", {}).get("n_used", len(prof.ids)), k, res["latency_ms"])
    return _payload(rt, prof, res, login)


class AdHocRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    repositories: list[str] = Field(min_length=1, max_length=200, description="Full names `owner/repo`.")
    k: int = Field(15, ge=1, le=config.MAX_K)
    n_topics: int = Field(4, ge=1, le=8)
    min_p: float = Field(0.3, ge=0.0, le=1.0)
    model_id: int | None = None
    quality: bool = Field(True, description="Rely only on repos with a usable README, and recommend only such repos.")


@app.post("/recommendations")
def recommendations_adhoc(body: AdHocRequest, _=Depends(auth.read_access)) -> dict:
    """Same thing from a list of repos (no GitHub profile): handy to try out a model."""
    with db.conn_ctx() as conn:
        rt = _resolve_model(conn, body.model_id)
        try:
            prof = rec.profile_from_names(conn, body.repositories)
        except rec.ProfileNotReady as e:
            raise HTTPException(409, {"message": str(e), **e.info}) from None
        res = rec.recommend(conn, rt, prof, body.k, n_topics=body.n_topics, min_p=body.min_p, quality=body.quality)
    return _payload(rt, prof, res, None)


# ------------------------------------------------------------------------------------------------------------------------
# serving metrics
# ------------------------------------------------------------------------------------------------------------------------
@app.get("/metrics/serving")
def serving_metrics(days: int = Query(7, ge=1, le=90), _=Depends(auth.read_access)) -> dict:
    with db.conn_ctx() as conn, conn.cursor() as cur:
        cur.execute("SELECT l.model_id, m.name, m.algorithm, count(*) AS calls, count(DISTINCT l.login) AS distinct_logins, "
                    "percentile_cont(0.5) WITHIN GROUP (ORDER BY l.latency_ms) AS p50_ms, percentile_cont(0.95) WITHIN GROUP (ORDER BY l.latency_ms) AS p95_ms, "
                    "avg(l.n_profile_repos) AS avg_profile_repos, avg(l.k) AS avg_k FROM topics.prediction_log l LEFT JOIN topics.model_versions m ON m.id = l.model_id "
                    "WHERE l.created_at > now() - make_interval(days => %s) GROUP BY 1, 2, 3 ORDER BY calls DESC", (days,))
        per_model = _rows(cur)
        cur.execute("SELECT date_trunc('day', created_at) AS day, count(*) AS calls FROM topics.prediction_log "
                    "WHERE created_at > now() - make_interval(days => %s) GROUP BY 1 ORDER BY 1", (days,))
        per_day = _rows(cur)
    for r in per_model:
        for key in ("p50_ms", "p95_ms", "avg_profile_repos", "avg_k"):
            if r[key] is not None:
                r[key] = round(float(r[key]), 2)
    return {"days": days, "per_model": per_model, "per_day": per_day}


@app.get("/metrics/overview")
def overview(_=Depends(auth.read_access)) -> dict:
    """Overview for the admin panel: corpus, coverage of the active version, versions, current job."""
    with db.conn_ctx() as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM embedding.repo_embeddings")
        n_emb = cur.fetchone()[0]
        cur.execute("SELECT count(*) FROM profiles.profiles")
        n_prof = cur.fetchone()[0]
        cur.execute("SELECT status, count(*) FROM topics.model_versions GROUP BY 1")
        by_status = dict(cur.fetchall())
        cur.execute("SELECT id, name, algorithm, n_topics FROM topics.model_versions WHERE status = 'active'")
        a = cur.fetchone()
        active, n_assigned = None, None
        if a:
            cur.execute("SELECT count(*) FROM topics.repo_assignments WHERE model_id = %s", (a[0],))
            n_assigned = cur.fetchone()[0]
            active = {"id": a[0], "name": a[1], "algorithm": a[2], "n_topics": a[3], "n_assigned_repos": n_assigned,
                      "n_unassigned_repos": n_emb - n_assigned if a[2] == "bertopic" else None}
        cur.execute(f"SELECT {JOB_COLS} FROM topics.jobs WHERE status IN ('running', 'queued') ORDER BY status DESC, id")
        pending = _rows(cur)
    return {"n_embeddings": n_emb, "n_profiles": n_prof, "models_by_status": by_status, "active_model": active, "pending_jobs": pending,
            "job_manager": "active" if _manager_running(app) else "inactive"}
