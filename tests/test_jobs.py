"""Gestionnaire de jobs : annulation, processus tué, redémarrage, verrou. Les commandes de job sont remplacées par des commandes factices."""
import sys
import time

from app.jobs import JobManager

from conftest import ADMIN, SMALL, wait_job, _su


def _q(sql, args=()):
    c = _su(); cur = c.cursor(); cur.execute(sql, args)
    rows = cur.fetchall() if cur.description else None
    c.commit(); c.close()
    return rows


def _with_cmd(client, cmd_factory):
    mgr = client.app.state.jobs
    old, mgr.cmd_factory = mgr.cmd_factory, cmd_factory
    return mgr, old


def test_killed_process_is_reported_as_failed(client, model_a):
    mgr, old = _with_cmd(client, lambda jid: [sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"])
    try:
        r = client.post(f"/models/{model_a}/evaluate", headers=ADMIN, json={})
        j = wait_job(client, r.json()["id"], 30)
    finally:
        mgr.cmd_factory = old
    assert j["status"] == "failed" and "mémoire" in j["message"]
    assert any(e["level"] == "error" for e in client.get(f"/jobs/{j['id']}").json()["events"])


def test_cancel_running_training_stops_process_and_frees_the_model(client, model_a):
    mgr, old = _with_cmd(client, lambda jid: [sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        r = client.post("/models", headers=ADMIN, json={"name": "to-cancel", "params": SMALL})
        jid, mid = r.json()["job"]["id"], r.json()["model"]["id"]
        for _ in range(50):
            if client.get(f"/jobs/{jid}").json()["status"] == "running":
                break
            time.sleep(0.2)
        assert client.get(f"/jobs/{jid}").json()["status"] == "running" and mgr.proc is not None
        pid = mgr.proc.pid
        assert client.post(f"/jobs/{jid}/cancel", headers=ADMIN).json()["status"] == "cancelled"
        for _ in range(60):
            if mgr.proc is None:
                break
            time.sleep(0.3)
    finally:
        mgr.cmd_factory = old
    assert mgr.proc is None
    import os
    try:
        os.kill(pid, 0); alive = True
    except ProcessLookupError:
        alive = False
    assert not alive
    assert client.get(f"/models/{mid}").json()["status"] == "failed"
    assert client.post(f"/jobs/{jid}/cancel", headers=ADMIN).status_code == 409           # déjà annulé
    client.delete(f"/models/{mid}", headers=ADMIN)


def test_queued_job_cancelled_before_start_and_one_job_at_a_time(client, model_a):
    mgr, old = _with_cmd(client, lambda jid: [sys.executable, "-c", "import time; time.sleep(3)"])
    try:
        j1 = client.post(f"/models/{model_a}/evaluate", headers=ADMIN, json={}).json()["id"]
        for _ in range(30):
            if client.get(f"/jobs/{j1}").json()["status"] == "running":
                break
            time.sleep(0.2)
        j2 = client.post(f"/models/{model_a}/evaluate", headers=ADMIN, json={}).json()["id"]
        time.sleep(1)
        assert client.get(f"/jobs/{j2}").json()["status"] == "queued"                   # un seul job à la fois
        assert client.post(f"/jobs/{j2}/cancel", headers=ADMIN).json()["status"] == "cancelled"
        wait_job(client, j1, 30)
    finally:
        mgr.cmd_factory = old
    time.sleep(1)
    assert client.get(f"/jobs/{j2}").json()["status"] == "cancelled"


def test_recover_marks_interrupted_work_as_failed(client):
    _q("INSERT INTO topics.model_versions (id, name, algorithm, status) VALUES (9001, 'orph', 'bertopic', 'training')")
    _q("INSERT INTO topics.jobs (id, kind, model_id, status, started_at) VALUES (9001, 'train', 9001, 'running', now())")
    JobManager().recover()
    assert _q("SELECT status FROM topics.jobs WHERE id = 9001")[0][0] == "failed"
    assert _q("SELECT status FROM topics.model_versions WHERE id = 9001")[0][0] == "failed"
    _q("DELETE FROM topics.model_versions WHERE id = 9001")


def test_only_one_manager_runs(client):
    assert client.app.state.jobs.enabled is True
    other = JobManager()
    assert other.start() is False and other.enabled is False                              # verrou consultatif déjà pris
    other.stop()


def test_failing_training_marks_model_failed(client):
    r = client.post("/models", headers=ADMIN, json={"name": "too-small", "params": {**SMALL, "sample_size": 100}})
    j = wait_job(client, r.json()["job"]["id"], 120)
    assert j["status"] == "failed" and "trop petit" in j["message"].lower()
    assert client.get(f"/models/{r.json()['model']['id']}").json()["status"] == "failed"
    client.delete(f"/models/{r.json()['model']['id']}", headers=ADMIN)
