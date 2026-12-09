"""Gestionnaire de jobs : un seul job à la fois, chacun dans un processus à part (`python -m app.worker <id>`).

- l'état vit dans la base (topics.jobs) : il survit à un redémarrage ; au démarrage, un job « running » est déclaré échoué ;
- un verrou consultatif PostgreSQL empêche deux instances du service de lancer des jobs en même temps ;
- annulation : l'API passe le job à « cancelled », le gestionnaire arrête alors le processus (SIGTERM puis SIGKILL) ;
- processus tué de l'extérieur (mémoire insuffisante, code -9) : détecté, job et modèle passés à « failed » avec une explication.
"""
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import config, db
from .training import assign

log = logging.getLogger("jobs")
ROOT = Path(__file__).resolve().parent.parent
LOCK_KEY = 7_393_201
KILL_GRACE = 10.0


def default_cmd(job_id: int) -> list[str]:
    return [sys.executable, "-m", "app.worker", str(job_id)]


class JobManager:
    def __init__(self, cmd_factory=default_cmd):
        self.cmd_factory = cmd_factory
        self.proc: subprocess.Popen | None = None
        self.job: dict | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock_conn = None
        self.enabled = False
        self._last_auto = 0.0

    # --- cycle de vie ---------------------------------------------------------------------------------------------
    def start(self) -> bool:
        try:
            self._lock_conn = db.connect()
            self._lock_conn.autocommit = True
            with self._lock_conn.cursor() as cur:
                cur.execute("SELECT pg_try_advisory_lock(%s)", (LOCK_KEY,))
                self.enabled = bool(cur.fetchone()[0])
        except Exception as e:                                           # base absente au démarrage : l'API reste utilisable, les jobs non
            log.warning("gestionnaire de jobs désactivé : %s", e)
            self.enabled = False
        if not self.enabled:
            log.warning("gestionnaire de jobs inactif (verrou pris par une autre instance, ou base injoignable)")
            return False
        self.recover()
        self._thread = threading.Thread(target=self._loop, name="job-manager", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        if self.proc and self.proc.poll() is None:
            self._terminate()
        if self._lock_conn is not None:
            try:
                self._lock_conn.close()
            except Exception:
                pass

    def recover(self) -> None:
        with db.conn_ctx() as conn, conn.cursor() as cur:
            cur.execute("UPDATE topics.jobs SET status = 'failed', message = 'Interrompu par un redémarrage du service', finished_at = now() "
                        "WHERE status = 'running' RETURNING id, kind, model_id")
            rows = cur.fetchall()
            for _, kind, model_id in rows:
                if kind == "train":
                    cur.execute("UPDATE topics.model_versions SET status = 'failed', finished_at = now(), "
                                "notes = COALESCE(notes || E'\\n', '') || 'Entraînement interrompu par un redémarrage du service.' "
                                "WHERE id = %s AND status = 'training'", (model_id,))
        if rows:
            log.warning("%d job(s) interrompu(s) par un redémarrage marqués échoués", len(rows))

    def _loop(self) -> None:
        while not self._stop.wait(config.JOB_POLL_SECONDS):
            try:
                self.tick()
            except Exception:
                log.exception("erreur du gestionnaire de jobs")

    # --- une itération (testable) -----------------------------------------------------------------------------------
    def tick(self) -> None:
        if self.proc is not None:
            self._watch()
            return
        self._start_next()
        if self.proc is None:
            self._maybe_auto_assign()

    def _start_next(self) -> None:
        with db.conn_ctx() as conn, conn.cursor() as cur:
            cur.execute("UPDATE topics.jobs SET status = 'running', started_at = now(), progress = 0, step = 'demarrage' "
                        "WHERE id = (SELECT id FROM topics.jobs WHERE status = 'queued' ORDER BY requested_at, id LIMIT 1 FOR UPDATE SKIP LOCKED) "
                        "RETURNING id, kind, model_id")
            row = cur.fetchone()
        if row is None:
            return
        job = {"id": row[0], "kind": row[1], "model_id": row[2]}
        env = dict(os.environ)
        n = config.TRAIN_CPUS if job["kind"] in ("train", "evaluate") else config.ASSIGN_CPUS
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env[var] = str(n)
        env.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
        try:
            self.proc = subprocess.Popen(self.cmd_factory(job["id"]), cwd=ROOT, env=env, start_new_session=True)
        except OSError as e:
            self._fail(job, f"Impossible de lancer le processus : {e}")
            return
        self.job = job
        log.info("job %s (%s) lancé, pid %s", job["id"], job["kind"], self.proc.pid)

    def _watch(self) -> None:
        job = self.job
        rc = self.proc.poll()
        if rc is None:
            with db.conn_ctx() as conn, conn.cursor() as cur:
                cur.execute("SELECT status FROM topics.jobs WHERE id = %s", (job["id"],))
                row = cur.fetchone()
            if row is None or row[0] == "cancelled":
                self._terminate()
                self._after_exit(job, cancelled=True)
            return
        self._after_exit(job, rc=rc)

    def _terminate(self) -> None:
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(KILL_GRACE)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        except ProcessLookupError:
            pass

    def _after_exit(self, job: dict, rc: int | None = None, cancelled: bool = False) -> None:
        self.proc, self.job = None, None
        with db.conn_ctx() as conn, conn.cursor() as cur:
            cur.execute("SELECT status FROM topics.jobs WHERE id = %s", (job["id"],))
            row = cur.fetchone()
            status = row[0] if row else None
            if status == "running":                                      # le processus a disparu sans conclure : tué, planté
                why = {-9: "Processus tué par le système (mémoire insuffisante ?).", -15: "Processus interrompu."}.get(
                    rc, f"Le processus s'est arrêté sans conclure (code {rc}).")
                cur.execute("UPDATE topics.jobs SET status = 'failed', message = %s, finished_at = now() WHERE id = %s", (why, job["id"]))
                cur.execute("INSERT INTO topics.job_events (job_id, level, message) VALUES (%s, 'error', %s)", (job["id"], why))
                status = "failed"
            if job["kind"] == "train" and status in ("failed", "cancelled"):
                note = "Entraînement annulé." if status == "cancelled" else "Entraînement échoué."
                cur.execute("UPDATE topics.model_versions SET status = 'failed', finished_at = now(), notes = COALESCE(notes || E'\\n', '') || %s "
                            "WHERE id = %s AND status = 'training'", (note, job["model_id"]))
            if job["kind"] == "train" and status == "done":
                cur.execute("SELECT params FROM topics.model_versions WHERE id = %s", (job["model_id"],))
                p = cur.fetchone()
                if p and p[0].get("auto_evaluate", True):
                    cur.execute("INSERT INTO topics.jobs (kind, model_id, requested_by) VALUES ('evaluate', %s, 'auto')", (job["model_id"],))
        log.info("job %s terminé : %s", job["id"], status)

    def _fail(self, job: dict, message: str) -> None:
        with db.conn_ctx() as conn, conn.cursor() as cur:
            cur.execute("UPDATE topics.jobs SET status = 'failed', message = %s, finished_at = now() WHERE id = %s", (message, job["id"]))
        self._after_exit(job, rc=-1)

    # --- rattachement automatique des nouveaux repos --------------------------------------------------------------------
    def _maybe_auto_assign(self) -> None:
        if config.AUTO_ASSIGN_MINUTES <= 0 or time.monotonic() - self._last_auto < config.AUTO_ASSIGN_MINUTES * 60:
            return
        self._last_auto = time.monotonic()
        with db.conn_ctx() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT id FROM topics.model_versions WHERE status = 'active' AND algorithm = 'bertopic'")
                row = cur.fetchone()
                cur.execute("SELECT 1 FROM topics.jobs WHERE status IN ('queued', 'running') LIMIT 1")
                busy = cur.fetchone() is not None
            if row is None or busy:
                return
            if assign.count_missing(conn, row[0]) > 0:
                with conn.cursor() as cur:
                    cur.execute("INSERT INTO topics.jobs (kind, model_id, params, requested_by) VALUES ('assign', %s, '{\"mode\": \"missing\"}', 'auto')", (row[0],))
                log.info("rattachement automatique mis en file pour le modèle %s", row[0])
