# GitRepoRecoBERTopic

MLOps **topics** service for GitRepoReco: trains BERTopic models on the corpus embeddings, manages their **versions**,
exposes their **metrics** and **recommends repos** to a GitHub user based on their starred / owned / followed repos.

```
website (Angular) ──► GitRepoRecoBERTopic (FastAPI, :32003) ──► PostgreSQL (role github_topics)
                        │   ▲                                  read: github, embedding, profiles
   website token ──►    │   └── GET /auth/me ──► analyzer      write: topics (versions, topics, centroids, assignments...)
                        └── 1 process per training run (python -m app.worker)
```

## Principles

- **Embeddings come from the database** (multilingual-e5-base, 768 dim, filled by the encoder): the service has neither torch nor a language model.
  BERTopic is installed without its dependencies; the image stays under 1 GB instead of ~6 GB.
- **Per-repo distribution** = `softmax(cos(embedding, centroid_k) / T)`. A matrix product and a softmax: identical for a corpus repo,
  a repo never seen before or a profile. (BERTopic's native probabilities go through UMAP and are not comparable between fit
  repos and new repos: see the exploration notebook.)
- **Artifacts in the database**: per version, the topics (words, size, label, hidden), the **centroids** (`vector(768)`), the exact
  hyperparameters, the data fingerprint, the metrics. That is everything prediction needs; the BERTopic pickle is not kept (useless for
  serving; a version can be replayed with its hyperparameters, the seed and the same data).
- **Assignment**: for each repo, its 20 main topics (`topics.repo_topics`, probability ≥ 0.001) and a summary (`repo_assignments`).
  New repos are assigned automatically (every `AUTO_ASSIGN_MINUTES`) to the active version.

## Resources and isolation

| | |
|---|---|
| Container | limits of **16 GB / 4 cores** (`docker-compose.yml`), not reservations: at rest, a few hundred MB |
| Training | **one process per job** (`python -m app.worker <job>`): when it ends (success, failure, cancellation) memory and cores are given back |
| Memory overrun | the training process has `oom_score_adj=1000`: it is the one the kernel kills, not the API; the job goes to `failed` with an explanation |
| Cores | `TRAIN_CPUS` (4) for BLAS / numba during a training or an evaluation, `ASSIGN_CPUS` (2) for an assignment |
| Concurrency | a single job at a time (queue); PostgreSQL advisory lock: only one instance of the service runs jobs |
| Prediction | API process, centroids in memory (~2 MB) + a few SQL queries; no GPU anywhere |
| Measurement | each training records duration per step and **peak memory** (`metrics.peak_rss_mb`): limits are tightened using real figures |

Never start uvicorn with `--workers`: the job manager lives in the API process.

## First start

1. **Setup** deployed (schema `topics` + role `github_topics`, variables `TOPICS_DB_USER` / `TOPICS_DB_PASSWORD`).
2. Portainer stack with `docker-compose.yml`: mandatory variable `POSTGRES_PASSWORD` (= `TOPICS_DB_PASSWORD`). Git tag `vX.Y.Z` → the workflow
   builds and pushes the image to ghcr.io. Domain `topics.gitreporeco.duckdns.org` → port 32003.
3. With an analyzer **admin** account (token from `POST /auth/login`), on `/docs` (*Authorize* button) or with `curl`:
   ```bash
   # a. train the first version: the defaults are those of the validated run (714 topics on the whole corpus)
   curl -X POST https://topics.gitreporeco.duckdns.org/models -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
        -d '{"name": "bertopic-v1"}'
   # b. follow: GET /jobs/<id> (progress, step, log); at the end the version is "candidate" and all repos are assigned
   # c. look at the metrics and topics (GET /models/<id>, /models/<id>/topics), hide the spam (PATCH /models/<id>/topics)
   # d. put into service
   curl -X POST https://topics.gitreporeco.duckdns.org/models/1/activate -H "Authorization: Bearer $TOKEN"
   ```
4. `GET /recommendations/<login>` for an already synchronized profile (analyzer `POST /profiles`).

## API

Open reads (`PUBLIC_READ=true`) or any account; actions = **admin**. Token: `Authorization: Bearer …` (the analyzer's).

| | |
|---|---|
| `GET /health`, `/version` | state (database, job manager, active version, current job) |
| `GET /params` | training hyperparameters: defaults, bounds, descriptions (for the website form) |
| `GET /models` · `GET /models/{id}` | versions; detail = hyperparameters, metrics, last evaluation, last jobs, number of assigned repos |
| `POST /models` 🔒 | new version: `{name, algorithm: "bertopic"\|"knn_embedding", params, from_model_id, notes}` → queues a training run (202) |
| `PATCH /models/{id}` 🔒 · `DELETE` 🔒 | rename / delete (not the active version, not during a job) |
| `POST /models/{id}/activate` 🔒 · `/archive` 🔒 | put into service (the previous one is archived; rolling back = reactivating it) |
| `POST /models/{id}/assign` 🔒 | assign the repos that arrived since (`missing`) or recompute everything (`all`) |
| `POST /models/{id}/evaluate` 🔒 · `GET /models/{id}/evaluations` | offline recommendation evaluation |
| `GET /models/{a}/compare/{b}` | difference between two versions: NMI, agreement, topics that appeared / disappeared |
| `GET /models/{id}/topics` · `/topics/{t}` | list (search, sort, pagination); detail with the most representative repos |
| `PATCH /models/{id}/topics` 🔒 | hide / unhide, rename topics (immediate effect, no retraining) |
| `GET /jobs` · `/jobs/{id}` · `POST /jobs/{id}/cancel` 🔒 | tracking (progress, step, log) and cancellation (the process is stopped) |
| `GET /recommendations/{login}` | recommended repos (`k`, `n_topics`, `min_p`, `model_id`); logged in `prediction_log` |
| `POST /recommendations` | same from a list of `owner/repo` (try a model without a profile) |
| `GET /metrics/serving` · `/metrics/overview` | calls, p50/p95 latency per version; corpus, coverage, running jobs |

### Recommendation

Profile = its repos **with an embedding** (weight: owned 1, starred 0.8, followed 0.5). Its distribution is the weighted mean of those of its
repos; hidden topics are dropped. The `k` slots are shared between its `n_topics` main interests according to their weight;
within each topic, ranking by embedding similarity to the profile center; the list is interleaved (the top covers all
interests). Excluded: the profile's repos, the user's repos, forks, archived, disabled. Each repo carries its interest and the profile
repo it is closest to (`similar_to`). Responses: `409` if the profile's repos are not yet vectorized, `404` unknown profile.

The `knn_embedding` version (baseline) recommends the nearest neighbors of the profile center, without topics. It serves as a reference
(`?model_id=`); without a vector index on `embedding.repo_embeddings` it is a full scan (~1 s): do not activate it in production.

## Metrics

- **Intrinsic** (at each training): number of topics, outlier rate, sizes (min / median / max), word diversity, **NPMI coherence**,
  similarity to the centroid (members / outliers), sharpness of the distributions (probability of the main topic, entropy, topics > 5%), **stability on
  hold-out** (outlier rate, agreement `transform` BERTopic / distribution), agreement with GitHub topics (homogeneity, completeness, V-measure),
  duration per step, peak memory.
- **Between versions**: `GET /models/{a}/compare/{b}`.
- **Offline recommendation** (`evaluate`): 25% of each profile's repos are hidden, recommendations are made with the rest; hit-rate, recall and NDCG @5/10/20
  against the kNN and popularity baselines, coverage, intra-list diversity, median popularity of the recommendations. **Only indicative while few
  profiles are ingested** (the `caveat` field says so): what matters is the comparison between versions on identical profiles.
- **Serving**: calls, latency, distinct profiles per version (`/metrics/serving`).

## Hyperparameters

`GET /params` gives the list. The three that set the granularity: `min_cluster_size` (smaller = more topics), `min_samples` (smaller = fewer
outliers), `umap_neighbors` (smaller = more local). `temperature` sets the sharpness of the distributions. Default values = run validated on the whole
corpus (714 topics, 60% outliers which still receive a reliable distribution). `max_features` bounds the c-TF-IDF matrix (the memory peak mostly comes
from counting bigrams before this cap).

## Tests

```bash
pip install -r requirements-dev.txt
pytest tests/test_units.py                                  # no database
# with a test database built by GitRepoSetup (schemas + github_topics role, password "tp"):
TOPICS_TEST_DB=1 TEST_PG_PORT=55432 pytest                  # 32 tests, ~70 s: real training in a subprocess
```

The database tests use synthetic data (`SV_*`, 20 themes) and simulate the analyzer.

## Known limitations

- A single instance of the service (the advisory lock protects against an accidental second start).
- 30 s authentication cache: a removed account or a changed role takes effect after that delay.
- Recommendations only cover repos already assigned to the active version; a freshly ingested profile has to wait for the encoder (409 until then).
- No rate limiting on public routes (each call is light: a few SQL queries).

## Recommendation quality (README filter)

A repo without a real README (empty, badges only, a few words) gets an embedding built from its name alone: it "looks like" many other
empty repos without sharing any topic. By default (`quality=true`, both recommendation endpoints) the service therefore:

- computes a profile's interests and center **only from its informative repos**: cleaned README (same cleaning as the training text) of at
  least `MIN_README_CHARS` characters, and a distribution that is not mostly in hidden (noise) topics (`MAX_HIDDEN_MASS`);
- **recommends only repos with such a README** (candidates are over-read `CANDIDATE_OVERFETCH` times, then filtered, so the list stays full);
- if fewer than `QUALITY_MIN_KEEP` profile repos qualify, completes with the ones that have the most text and sets `profile.fallback: true`.

The response `profile` block reports `n_repos`, `n_used`, `n_excluded_no_readme`, `n_excluded_off_topic`, `fallback`. `?quality=false`
(or `"quality": false` in the POST body) gives the previous behavior. The offline evaluation does not use the filter, so its metrics stay
comparable across versions. No schema change; settings: `MIN_README_CHARS` (200), `QUALITY_MIN_KEEP` (3), `MAX_HIDDEN_MASS` (0.5),
`CANDIDATE_OVERFETCH` (6). Tests: `tests/test_quality.py` (no database).
