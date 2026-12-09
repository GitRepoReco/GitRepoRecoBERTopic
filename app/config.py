"""Configuration du service : tout vient de variables d'environnement (voir .env.example)."""
import os


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


def _list(name: str, default: str) -> list[str]:
    return [x.strip().rstrip("/") for x in os.getenv(name, default).split(",") if x.strip()]


APP_VERSION = os.getenv("APP_VERSION", "dev")

# --- base de données : rôle `github_topics` (lecture sur github/embedding/profiles, écriture sur topics) ----------------
DB = dict(
    host=os.getenv("POSTGRES_HOST", "localhost"),
    port=int(os.getenv("POSTGRES_PORT", "5432")),
    dbname=os.getenv("POSTGRES_DB", "github_data"),
    user=os.getenv("POSTGRES_USER", "github_topics"),
    password=os.getenv("POSTGRES_PASSWORD", ""),
    connect_timeout=int(os.getenv("POSTGRES_CONNECT_TIMEOUT", "10")),
    keepalives=1, keepalives_idle=30, keepalives_interval=10, keepalives_count=5,
)
POOL_MAX = int(os.getenv("DB_POOL_MAX", "8"))

# --- authentification : on délègue à l'analyzer (GET /auth/me avec le même jeton) -------------------------------------
ANALYZER_URL = os.getenv("ANALYZER_URL", "https://analyzer.gitreporeco.duckdns.org").rstrip("/")
AUTH_CACHE_SECONDS = float(os.getenv("AUTH_CACHE_SECONDS", "30"))
AUTH_TIMEOUT_SECONDS = float(os.getenv("AUTH_TIMEOUT_SECONDS", "5"))
PUBLIC_READ = _bool("PUBLIC_READ", True)       # True : lectures (modèles, métriques, recommandations) sans compte ; actions = admin

CORS_ORIGINS = _list("CORS_ORIGINS", "https://gitreporeco.duckdns.org,http://gitreporeco.duckdns.org,"
                                     "https://reporeco.duckdns.org,http://reporeco.duckdns.org,http://localhost:4200")

# --- ressources de l'entraînement (le conteneur porte en plus ses plafonds : 16 Go / 4 cœurs) -------------------------
TRAIN_CPUS = int(os.getenv("TRAIN_CPUS", "4"))       # threads BLAS / numba du processus d'entraînement
ASSIGN_CPUS = int(os.getenv("ASSIGN_CPUS", "2"))
JOB_POLL_SECONDS = float(os.getenv("JOB_POLL_SECONDS", "2"))
AUTO_ASSIGN_MINUTES = int(os.getenv("AUTO_ASSIGN_MINUTES", "60"))   # 0 : désactivé. Classe les repos arrivés depuis l'entraînement.

# --- stockage des distributions ----------------------------------------------------------------------------------------
TOP_K_TOPICS = int(os.getenv("TOP_K_TOPICS", "20"))        # topics conservés par repo (le reste de la masse est négligeable)
MIN_STORE_PROB = float(os.getenv("MIN_STORE_PROB", "0.001"))
ASSIGN_BATCH = int(os.getenv("ASSIGN_BATCH", "5000"))

# --- recommandations ---------------------------------------------------------------------------------------------------
RELATION_WEIGHTS = {"owned": 1.0, "starred": 0.8, "watching": 0.5}
MAX_K = 50
