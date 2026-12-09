"""Suivi d'un job : progression, étape, message et journal d'événements, écrits sur une connexion dédiée (autocommit)
pour que le site voie l'avancement en direct, même pendant une longue transaction du job."""
import logging
import sys
import threading
import time

from .. import db

log = logging.getLogger("job")


class JobLog:
    def __init__(self, job_id: int):
        self.job_id = job_id
        self.conn = db.connect()
        self.conn.autocommit = True
        self._lock = threading.Lock()
        self._t0 = time.time()

    def progress(self, value: float, step: str | None = None, message: str | None = None) -> None:
        value = min(1.0, max(0.0, float(value)))
        with self._lock, self.conn.cursor() as cur:
            cur.execute("UPDATE topics.jobs SET progress = %s, step = COALESCE(%s, step), message = COALESCE(%s, message) WHERE id = %s",
                        (value, step, message, self.job_id))

    def event(self, message: str, level: str = "info") -> None:
        print(f"[job {self.job_id}] {level}: {message}", file=sys.stdout, flush=True)
        with self._lock, self.conn.cursor() as cur:
            cur.execute("INSERT INTO topics.job_events (job_id, level, message) VALUES (%s, %s, %s)", (self.job_id, level, message[:4000]))

    def heartbeat(self, label: str, every: float = 30.0):
        """Thread qui met à jour le message pendant une étape longue sans point d'étape (UMAP + HDBSCAN)."""
        stop = threading.Event()
        t0 = time.time()

        def run():
            while not stop.wait(every):
                try:
                    self.progress(self._current(), message=f"{label} : en cours depuis {(time.time() - t0) / 60:.0f} min")
                except Exception:      # le suivi ne doit jamais faire échouer l'entraînement
                    pass

        th = threading.Thread(target=run, daemon=True)
        th.start()

        class _Ctx:
            def __enter__(s): return s
            def __exit__(s, *a): stop.set(); th.join(timeout=2)
        return _Ctx()

    def _current(self) -> float:
        with self._lock, self.conn.cursor() as cur:
            cur.execute("SELECT progress FROM topics.jobs WHERE id = %s", (self.job_id,))
            row = cur.fetchone()
        return float(row[0]) if row else 0.0

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass
