"""Accès PostgreSQL : un petit pool pour l'API, des connexions dédiées pour les processus d'entraînement."""
import contextlib
import threading

import psycopg2
from psycopg2.pool import ThreadedConnectionPool

from . import config

_pool: ThreadedConnectionPool | None = None
_lock = threading.Lock()


def connect(**overrides):
    return psycopg2.connect(**{**config.DB, **overrides})


def _get_pool() -> ThreadedConnectionPool:
    global _pool
    with _lock:
        if _pool is None:
            _pool = ThreadedConnectionPool(1, config.POOL_MAX, **config.DB)
        return _pool


def close_pool() -> None:
    global _pool
    with _lock:
        if _pool is not None:
            _pool.closeall()
            _pool = None


@contextlib.contextmanager
def conn_ctx():
    """Connexion du pool ; commit si tout va bien, rollback sinon ; une connexion cassée n'est pas remise dans le pool."""
    pool = _get_pool()
    conn = pool.getconn()
    broken = False
    try:
        yield conn
        conn.commit()
    except psycopg2.OperationalError:
        broken = True
        raise
    except BaseException:
        if not conn.closed:
            conn.rollback()
        raise
    finally:
        pool.putconn(conn, close=broken or conn.closed != 0)
