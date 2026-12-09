# GitRepoRecoBERTopic

Service MLOps de **topics** pour GitRepoReco : entraîne des modèles BERTopic sur les embeddings du corpus, gère leurs **versions**,
expose leurs **métriques** et **conseille des repos** à un utilisateur GitHub à partir de ses repos étoilés / possédés / suivis.

```
site (Angular) ──► GitRepoRecoBERTopic (FastAPI, :32003) ──► PostgreSQL (rôle github_topics)
                        │   ▲                                  lecture : github, embedding, profiles
   jeton du site ──►    │   └── GET /auth/me ──► analyzer      écriture : topics (versions, topics, centroïdes, rattachements...)
                        └── 1 processus par entraînement (python -m app.worker)
```

## Principes

- **Les embeddings viennent de la base** (multilingual-e5-base, 768 dim, remplis par l'encodeur) : le service n'a ni torch ni modèle de langue.
  BERTopic est installé sans ses dépendances ; l'image reste sous 1 Go au lieu de ~6 Go.
- **Distribution par repo** = `softmax(cos(embedding, centroïde_k) / T)`. Un produit matriciel et un softmax : identique pour un repo du
  corpus, un repo jamais vu ou un profil. (Les probabilités natives de BERTopic passent par UMAP et ne sont pas comparables entre repos du
  fit et repos neufs : voir le notebook d'exploration.)
- **Artefacts en base** : par version, les topics (mots, taille, label, masqué), les **centroïdes** (`vector(768)`), les hyperparamètres
  exacts, l'empreinte des données, les métriques. C'est tout ce dont la prédiction a besoin ; le pickle BERTopic n'est pas conservé (inutile pour
  servir ; une version se rejoue avec ses hyperparamètres, la graine et les mêmes données).
- **Rattachement** : pour chaque repo, ses 20 topics principaux (`topics.repo_topics`, probabilité ≥ 0,001) et un résumé (`repo_assignments`).
  Les nouveaux repos sont rattachés automatiquement (toutes les `AUTO_ASSIGN_MINUTES`) à la version active.

## Ressources et isolation

| | |
|---|---|
| Conteneur | plafonds **16 Go / 4 cœurs** (`docker-compose.yml`), pas des réservations : au repos, quelques centaines de Mo |
| Entraînement | **un processus par job** (`python -m app.worker <job>`) : à sa fin (succès, échec, annulation) la mémoire et les cœurs sont rendus |
| Dépassement mémoire | le processus d'entraînement a `oom_score_adj=1000` : c'est lui que le noyau tue, pas l'API ; le job passe à `failed` avec l'explication |
| Cœurs | `TRAIN_CPUS` (4) pour BLAS / numba pendant un entraînement ou une évaluation, `ASSIGN_CPUS` (2) pour un rattachement |
| Concurrence | un seul job à la fois (file d'attente) ; verrou consultatif PostgreSQL : une seule instance du service exécute des jobs |
| Prédiction | processus de l'API, centroïdes en mémoire (~2 Mo) + quelques requêtes SQL ; pas de GPU nulle part |
| Mesure | chaque entraînement enregistre durée par étape et **pic mémoire** (`metrics.peak_rss_mb`) : on resserre les plafonds avec des chiffres réels |

Ne jamais lancer uvicorn avec `--workers` : le gestionnaire de jobs vit dans le processus de l'API.

## Premier démarrage

1. **Setup** déployé (schéma `topics` + rôle `github_topics`, variables `TOPICS_DB_USER` / `TOPICS_DB_PASSWORD`).
2. Stack Portainer avec `docker-compose.yml` : variable obligatoire `POSTGRES_PASSWORD` (= `TOPICS_DB_PASSWORD`). Tag git `vX.Y.Z` → le workflow
   construit et pousse l'image sur ghcr.io. Domaine `topics.gitreporeco.duckdns.org` → port 32003.
3. Avec un compte **admin** de l'analyzer (jeton de `POST /auth/login`), sur `/docs` (bouton *Authorize*) ou en `curl` :
   ```bash
   # a. entraîner la première version : les valeurs par défaut sont celles du run validé (714 topics sur le corpus entier)
   curl -X POST https://topics.gitreporeco.duckdns.org/models -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
        -d '{"name": "bertopic-v1"}'
   # b. suivre : GET /jobs/<id> (progression, étape, journal) ; à la fin la version est « candidate » et tous les repos sont rattachés
   # c. regarder les métriques et les topics (GET /models/<id>, /models/<id>/topics), masquer le spam (PATCH /models/<id>/topics)
   # d. mettre en service
   curl -X POST https://topics.gitreporeco.duckdns.org/models/1/activate -H "Authorization: Bearer $TOKEN"
   ```
4. `GET /recommendations/<login>` pour un profil déjà synchronisé (analyzer `POST /profiles`).

## API

Lectures libres (`PUBLIC_READ=true`) ou n'importe quel compte ; actions = **admin**. Jeton : `Authorization: Bearer …` (celui de l'analyzer).

| | |
|---|---|
| `GET /health`, `/version` | état (base, gestionnaire de jobs, version active, job en cours) |
| `GET /params` | hyperparamètres d'entraînement : défauts, bornes, descriptions (pour le formulaire du site) |
| `GET /models` · `GET /models/{id}` | versions ; détail = hyperparamètres, métriques, dernière évaluation, derniers jobs, nombre de repos rattachés |
| `POST /models` 🔒 | nouvelle version : `{name, algorithm: "bertopic"\|"knn_embedding", params, from_model_id, notes}` → met un entraînement en file (202) |
| `PATCH /models/{id}` 🔒 · `DELETE` 🔒 | renommer / supprimer (pas la version active, pas pendant un job) |
| `POST /models/{id}/activate` 🔒 · `/archive` 🔒 | mise en service (l'ancienne est archivée ; retour arrière = réactiver) |
| `POST /models/{id}/assign` 🔒 | rattacher les repos arrivés depuis (`missing`) ou tout recalculer (`all`) |
| `POST /models/{id}/evaluate` 🔒 · `GET /models/{id}/evaluations` | évaluation de recommandation hors ligne |
| `GET /models/{a}/compare/{b}` | écart entre deux versions : NMI, accord, topics apparus / disparus |
| `GET /models/{id}/topics` · `/topics/{t}` | liste (recherche, tri, pagination) ; détail avec repos les plus représentatifs |
| `PATCH /models/{id}/topics` 🔒 | masquer / démasquer, renommer des topics (effet immédiat, sans réentraînement) |
| `GET /jobs` · `/jobs/{id}` · `POST /jobs/{id}/cancel` 🔒 | suivi (progression, étape, journal) et annulation (le processus est arrêté) |
| `GET /recommendations/{login}` | repos conseillés (`k`, `n_topics`, `min_p`, `model_id`) ; journalisé dans `prediction_log` |
| `POST /recommendations` | idem à partir d'une liste `owner/repo` (essayer un modèle sans profil) |
| `GET /metrics/serving` · `/metrics/overview` | appels, latence p50/p95 par version ; corpus, couverture, jobs en cours |

### Recommandation

Profil = ses repos **avec embedding** (poids : possédé 1, étoilé 0,8, suivi 0,5). Sa distribution est la moyenne pondérée de celles de ses
repos ; les topics masqués sont écartés. Les `k` places sont réparties entre ses `n_topics` principaux centres d'intérêt selon leur poids ;
dans chaque topic, classement par similarité d'embedding avec le centre du profil ; la liste est entrelacée (le haut couvre tous les
intérêts). Sont exclus : repos du profil, repos de l'utilisateur, forks, archivés, désactivés. Chaque repo porte son intérêt et le repo du
profil dont il est le plus proche (`similar_to`). Réponses : `409` si les repos du profil ne sont pas encore vectorisés, `404` profil inconnu.

La version `knn_embedding` (baseline) recommande les plus proches voisins du centre du profil, sans topics. Elle sert de référence
(`?model_id=`) ; sans index vectoriel sur `embedding.repo_embeddings` c'est un parcours complet (~1 s) : à ne pas activer en production.

## Métriques

- **Intrinsèques** (à chaque entraînement) : nombre de topics, taux d'outliers, tailles (min / médiane / max), diversité des mots, **cohérence NPMI**,
  similarité au centroïde (membres / outliers), netteté des distributions (proba du topic principal, entropie, topics > 5 %), **stabilité sur
  hold-out** (taux d'outliers, accord `transform` BERTopic / distribution), accord avec les topics GitHub (homogénéité, complétude, V-measure),
  durée par étape, pic mémoire.
- **Entre versions** : `GET /models/{a}/compare/{b}`.
- **Recommandation hors ligne** (`evaluate`) : on cache 25 % des repos de chaque profil, on recommande avec le reste ; hit-rate, recall et NDCG @5/10/20
  contre les références kNN et popularité, couverture, diversité intra-liste, popularité médiane des recommandations. **Indicatif tant que peu de
  profils sont ingérés** (le champ `caveat` le dit) : ce qui compte est la comparaison entre versions à profils identiques.
- **Service** : appels, latence, profils distincts par version (`/metrics/serving`).

## Hyperparamètres

`GET /params` donne la liste. Les trois qui règlent la granularité : `min_cluster_size` (plus petit = plus de topics), `min_samples` (plus petit = moins
d'outliers), `umap_neighbors` (plus petit = plus local). `temperature` règle la netteté des distributions. Valeurs par défaut = run validé sur le corpus
entier (714 topics, 60 % d'outliers qui reçoivent quand même une distribution fiable). `max_features` borne la matrice c-TF-IDF (le pic mémoire vient surtout
du comptage des bigrammes avant ce plafond).

## Tests

```bash
pip install -r requirements-dev.txt
pytest tests/test_units.py                                  # sans base
# avec une base de test construite par GitRepoSetup (schémas + rôle github_topics, mot de passe « tp ») :
TOPICS_TEST_DB=1 TEST_PG_PORT=55432 pytest                  # 32 tests, ~70 s : entraînement réel en sous-processus
```

Les tests de base utilisent des données synthétiques (`SV_*`, 20 thèmes) et simulent l'analyzer.

## Limites connues

- Une seule instance du service (le verrou consultatif protège d'un second démarrage accidentel).
- Cache d'authentification de 30 s : un compte retiré ou un rôle changé prend effet avec ce délai.
- Les recommandations ne portent que sur les repos déjà rattachés à la version active ; un profil fraîchement ingéré doit attendre l'encodeur (409 d'ici là).
- Pas de limitation de débit sur les routes publiques (chaque appel est léger : quelques requêtes SQL).
