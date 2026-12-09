"""Authentification déléguée à l'analyzer : le jeton reçu est présenté à GET {ANALYZER_URL}/auth/me.

Choix de simplicité assumé : les comptes et les rôles restent gérés à un seul endroit (l'analyzer). Le résultat est mis en
cache AUTH_CACHE_SECONDS (30 s) pour ne pas appeler l'analyzer à chaque requête : retirer un compte ou changer un rôle prend
donc effet avec au plus ce délai. Une erreur réseau n'est jamais mise en cache et donne un 503, pas un 401.
"""
import hashlib
import threading
import time

import httpx
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from . import config

_cache: dict[str, tuple[float, dict | None]] = {}
_lock = threading.Lock()
_client: httpx.Client | None = None
NEGATIVE_TTL = 5.0


def _http() -> httpx.Client:
    global _client
    if _client is None:
        _client = httpx.Client(timeout=config.AUTH_TIMEOUT_SECONDS)
    return _client


def _fetch_me(token: str) -> dict | None:
    """Appel réel à l'analyzer. None si le jeton est refusé ; HTTPException 503 si l'analyzer est injoignable."""
    try:
        r = _http().get(f"{config.ANALYZER_URL}/auth/me", headers={"Authorization": f"Bearer {token}"})
    except httpx.HTTPError:
        raise HTTPException(503, "Service d'authentification injoignable.") from None
    if r.status_code in (401, 403):
        return None
    if r.status_code != 200:
        raise HTTPException(503, f"Service d'authentification : réponse inattendue ({r.status_code}).")
    data = r.json()
    if data.get("role") not in ("viewer", "admin") or not data.get("username"):
        raise HTTPException(503, "Service d'authentification : réponse invalide.")
    return {"id": data.get("id"), "username": data["username"], "role": data["role"]}


def authenticate(token: str) -> dict | None:
    key = hashlib.sha256(token.encode()).hexdigest()
    now = time.monotonic()
    with _lock:
        hit = _cache.get(key)
        if hit and hit[0] > now:
            return hit[1]
    user = _fetch_me(token)
    ttl = config.AUTH_CACHE_SECONDS if user else NEGATIVE_TTL
    with _lock:
        if len(_cache) > 2000:
            for k in [k for k, v in _cache.items() if v[0] <= now]:
                _cache.pop(k, None)
            if len(_cache) > 2000:
                _cache.clear()
        _cache[key] = (now + ttl, user)
    return user


def clear_cache() -> None:
    with _lock:
        _cache.clear()


_scheme = HTTPBearer(auto_error=False, description="Jeton obtenu sur l'analyzer (POST /auth/login).")


def optional_user(creds: HTTPAuthorizationCredentials | None = Depends(_scheme)) -> dict | None:
    token = creds.credentials.strip() if creds and creds.credentials.strip() else None
    if token is None:
        return None
    user = authenticate(token)
    if user is None:
        raise HTTPException(401, "Jeton invalide ou expiré.", headers={"WWW-Authenticate": "Bearer"})
    return user


def require_user(user: dict | None = Depends(optional_user)) -> dict:
    if user is None:
        raise HTTPException(401, "Authentification requise.", headers={"WWW-Authenticate": "Bearer"})
    return user


def require_admin(user: dict = Depends(require_user)) -> dict:
    if user["role"] != "admin":
        raise HTTPException(403, "Réservé aux administrateurs.")
    return user


def read_access(user: dict | None = Depends(optional_user)) -> dict | None:
    """Lectures : libres si PUBLIC_READ, sinon un compte (viewer ou admin) est requis."""
    if not config.PUBLIC_READ and user is None:
        raise HTTPException(401, "Authentification requise.", headers={"WWW-Authenticate": "Bearer"})
    return user
