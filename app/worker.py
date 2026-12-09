"""Processus d'un job (entraînement, rattachement ou évaluation) : `python -m app.worker <job_id>`.

Lancé par le gestionnaire de jobs dans un PROCESSUS À PART : à sa sortie (succès, échec ou annulation) la mémoire et les cœurs
sont rendus au système, et si la mémoire dépasse le plafond du conteneur c'est ce processus que le noyau tue, pas l'API.
"""
import gc
import json
import sys
import traceback

from . import db
from .params import TrainParams
from .training import assign, fit
from .training.joblog import JobLog


def _prefer_to_be_killed_first() -> None:
    try:
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write("1000")
    except OSError:
        pass


def run(job_id: int) -> int:
    _prefer_to_be_killed_first()
    job = JobLog(job_id)
    conn = db.connect()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT kind, model_id, params, status FROM topics.jobs WHERE id = %s", (job_id,))
            row = cur.fetchone()
        conn.commit()
        if row is None or row[3] != "running":
            job.event(f"job {job_id} absent ou non démarré (statut {row[3] if row else None})", "error")
            return 2
        kind, model_id, jparams, _ = row
        job.event(f"Démarrage ({kind}, modèle {model_id})")
        message = "Terminé"
        if kind == "train":
            with conn.cursor() as cur:
                cur.execute("SELECT params FROM topics.model_versions WHERE id = %s", (model_id,))
                p = TrainParams(**cur.fetchone()[0])
            conn.commit()
            m = fit.train(conn, job, model_id, p)
            gc.collect()
            assign.assign(conn, model_id, "all", job, 0.9, 0.99)
            with conn.cursor() as cur:
                cur.execute("UPDATE topics.model_versions SET status = 'candidate', finished_at = now() WHERE id = %s AND status = 'training'", (model_id,))
            conn.commit()
            message = f"{m['n_topics']} topics, {m['outlier_rate']:.1%} d'outliers, pic mémoire {m['peak_rss_mb']} Mo"
        elif kind == "assign":
            r = assign.assign(conn, model_id, jparams.get("mode", "missing"), job)
            message = f"{r['assigned']:,} repos rattachés"
        elif kind == "evaluate":
            from . import evaluation
            r = evaluation.evaluate(conn, job, model_id, jparams)
            message = f"{r['n_profiles']} profil(s) évalué(s)"
        else:
            raise ValueError(f"type de job inconnu : {kind}")
        with conn.cursor() as cur:
            cur.execute("UPDATE topics.jobs SET status = 'done', progress = 1, step = 'termine', message = %s, finished_at = now() "
                        "WHERE id = %s AND status = 'running'", (message, job_id))
        conn.commit()
        job.event(message)
        return 0
    except BaseException as e:                                      # noqa : on veut aussi journaliser un KeyboardInterrupt / SystemExit
        try:
            conn.rollback()
        except Exception:
            pass
        detail = f"{type(e).__name__}: {e}"
        job.event(detail + "\n" + traceback.format_exc()[-3000:], "error")
        try:
            with conn.cursor() as cur:
                cur.execute("UPDATE topics.jobs SET status = 'failed', message = %s, finished_at = now() WHERE id = %s AND status = 'running'",
                            (detail[:500], job_id))
                cur.execute("UPDATE topics.model_versions SET status = 'failed', finished_at = now(), notes = COALESCE(notes || E'\\n', '') || %s "
                            "WHERE id = (SELECT model_id FROM topics.jobs WHERE id = %s AND kind = 'train') AND status = 'training'",
                            (f"Échec : {detail[:300]}", job_id))
            conn.commit()
        except Exception:
            pass
        return 1
    finally:
        job.close()
        conn.close()


if __name__ == "__main__":
    sys.exit(run(int(sys.argv[1])))
