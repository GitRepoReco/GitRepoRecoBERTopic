"""Service configuration: everything comes from environment variables (see .env.example)."""
import os


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


def _list(name: str, default: str) -> list[str]:
    return [x.strip().rstrip("/") for x in os.getenv(name, default).split(",") if x.strip()]


APP_VERSION = os.getenv("APP_VERSION", "dev")

# --- database: role `github_topics` (read on github/embedding/profiles, write on topics) ---------------------------------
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

# --- authentication: delegated to the analyzer (GET /auth/me with the same token) --------------------------------------
ANALYZER_URL = os.getenv("ANALYZER_URL", "https://analyzer.gitreporeco.duckdns.org").rstrip("/")
AUTH_CACHE_SECONDS = float(os.getenv("AUTH_CACHE_SECONDS", "30"))
AUTH_TIMEOUT_SECONDS = float(os.getenv("AUTH_TIMEOUT_SECONDS", "5"))
PUBLIC_READ = _bool("PUBLIC_READ", True)       # True: reads (models, metrics, recommendations) need no account; actions = admin

CORS_ORIGINS = _list("CORS_ORIGINS", "https://gitreporeco.duckdns.org,http://gitreporeco.duckdns.org,"
                                     "https://reporeco.duckdns.org,http://reporeco.duckdns.org,http://localhost:4200")

# --- training resources (the container also enforces its own limits: 16 GB / 4 cores) -----------------------------------
TRAIN_CPUS = int(os.getenv("TRAIN_CPUS", "4"))       # BLAS / numba threads of the training process
ASSIGN_CPUS = int(os.getenv("ASSIGN_CPUS", "2"))
JOB_POLL_SECONDS = float(os.getenv("JOB_POLL_SECONDS", "2"))
AUTO_ASSIGN_MINUTES = int(os.getenv("AUTO_ASSIGN_MINUTES", "60"))   # 0: disabled. Classifies repos that arrived since training.

# --- distribution storage ---------------------------------------------------------------------------------------------
TOP_K_TOPICS = int(os.getenv("TOP_K_TOPICS", "20"))        # topics kept per repo (the rest of the mass is negligible)
MIN_STORE_PROB = float(os.getenv("MIN_STORE_PROB", "0.001"))
ASSIGN_BATCH = int(os.getenv("ASSIGN_BATCH", "5000"))

# --- recommendations --------------------------------------------------------------------------------------------------
RELATION_WEIGHTS = {"owned": 1.0, "starred": 0.8, "watching": 0.5}
MAX_K = 50

# --- recommendation quality: only repos with a real README are used as a basis, and only such repos are recommended ---------
# A repo is "readable" when its README, once cleaned like the training text (badges, images, code, links, boilerplate removed),
# still has at least MIN_README_CHARS characters. An empty README gives an embedding built from the name alone: it "looks like"
# lots of other empty repos without any real topic in common.
MIN_README_CHARS = int(os.getenv("MIN_README_CHARS", "200"))
QUALITY_MIN_KEEP = int(os.getenv("QUALITY_MIN_KEEP", "3"))             # below this many usable profile repos, the best remaining ones complete the set
MAX_HIDDEN_MASS = float(os.getenv("MAX_HIDDEN_MASS", "0.5"))           # a profile repo whose topic mass is mostly in hidden (noise) topics is left out
CANDIDATE_OVERFETCH = int(os.getenv("CANDIDATE_OVERFETCH", "6"))       # candidates read per slot before dropping the ones without README
