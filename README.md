# Amazon Recs — Full-Stack Recommendation Platform with Closed-Loop MLOps

> A recommendation system that doesn't just serve a trained model — it retrains itself. Live user ratings flow through an automated hourly Airflow pipeline that retrains the production model and hot-reloads it into the running server, with zero manual intervention, verified end to end with real before/after evidence.

**Live demo:** https://amazon-recs-frontend-761723370099.us-central1.run.app
**API:** https://amazon-recs-backend-761723370099.us-central1.run.app
*(Live demo depends on a live Anthropic API key and active GCP billing credits — see [Live Demo Status](#12-live-demo-status) below. Screenshots and local setup instructions are provided either way.)*

**Repository:** https://github.com/AddankiVeerababu/amazon-recs

---

## Table of Contents
1. [Problem Statement](#1-problem-statement)
2. [Solution Overview](#2-solution-overview)
3. [Architecture](#3-architecture)
4. [Model Selection — Comparison and Results](#4-model-selection--comparison-and-results)
5. [Technology Stack](#5-technology-stack)
6. [Repository Structure](#6-repository-structure)
7. [Closed-Loop MLOps Design](#7-closed-loop-mlops-design)
8. [Every Threshold and Parameter, and Why](#8-every-threshold-and-parameter-and-why)
9. [How to Run Locally](#9-how-to-run-locally)
10. [Screenshots](#10-screenshots)
11. [Honest Limitations](#11-honest-limitations)
12. [Live Demo Status](#12-live-demo-status)

---

## 1. Problem Statement

A trained recommendation model goes stale the moment a real user interacts with it. A user can rate dozens of items in an app and receive the exact same generic recommendations indefinitely, because nothing feeds their activity back into the model — most systems train once and serve forever. Solving this properly requires a real retraining pipeline, not just a bigger or better one-time model.

Separately, building a genuinely production-grade recommender requires the full stack working together: real data engineering (not a pre-cleaned CSV), a rigorous model comparison with honest evaluation, a real backend serving live traffic, and real cloud infrastructure — not just a notebook.

## 2. Solution Overview

Amazon Recs is a full-stack movie/TV recommendation platform built on the Amazon Reviews 2023 dataset (7.4M ratings, 748K items). Six recommendation architectures were compared head-to-head with rigorous, evidence-based evaluation to select the production model; the winner is served through a FastAPI backend with JWT auth; a Claude Haiku layer explains recommendations in plain language while being explicitly barred from influencing the actual ranking decision; and — the core engineering achievement — **the system automatically retrains itself** on live user activity every hour via Apache Airflow, with the new model hot-reloaded into the running server with no downtime.

Every layer runs on real infrastructure: PostgreSQL + dbt for dimensional modeling, Airflow for orchestration, and a genuine GCP deployment (Cloud Run + Cloud SQL).

## 3. Architecture

### 3.1 High-Level Flow
Raw Amazon Reviews data
-> ingest, validate, preprocess
-> PostgreSQL (dimensional model via dbt, SCD Type 2 on user profiles)
-> 6-model comparison, ALS selected for production serving
-> FastAPI backend serves recommendations + Claude Haiku explanation
-> React frontend (signup -> browse/search/rate -> recommendations -> signout)
-> Live user ratings feed an hourly Airflow retraining loop back into the served model
### 3.2 Low-Level Architecture Diagram
┌─────────────────────────────────────────────────────────────────────────┐
│ DATA ENGINEERING │
│ │
│ Amazon Reviews 2023 (McAuley Lab) ── 7.4M ratings, 748K items │
│ │ │
│ ▼ │
│ ingest → validate (Pandera) → preprocess (ftfy, genre whitelist) │
│ │ │
│ ▼ │
│ PostgreSQL ── fact_ratings / dim_movie / dim_user (raw load) │
│ │ │
│ ▼ │
│ dbt ── staging → marts (fact/dim) → dim_user_snapshot (SCD Type 2) │
│ │ │
│ ▼ │
│ Apache Airflow ── orchestrates the full pipeline above (8 tasks) │
└─────────────────────────────────────────────────────────────────────────┘
│
▼
┌─────────────────────────────────────────────────────────────────────────┐
│ MACHINE LEARNING — 6-model comparison │
│ │
│ Popularity → Item-KNN → ALS (production) → LightGBM → Two-Tower (PyTorch)│
│ Evaluated: Recall@K / NDCG@K / MAP@10, temporal train/test split │
│ MLflow experiment tracking │
└─────────────────────────────────────────────────────────────────────────┘
│
▼
┌─────────────────────────────────────────────────────────────────────────┐
│ CLOSED-LOOP MLOPS (the core engineering achievement of this project) │
│ │
│ Live app_ratings (Postgres) ──┐ │
│ ▼ │
│ retrain_als.py (hourly, via Airflow retrain_als_pipeline)│
│ combines 7.4M historical + live app ratings │
│ │ │
│ ▼ │
│ POST /admin/reload-model ──► hot-reloads the live model │
│ (verified: no server restart) │
└─────────────────────────────────────────────────────────────────────────┘
│
▼
┌─────────────────────────────────────────────────────────────────────────┐
│ BACKEND (FastAPI) — Cloud Run │
│ │
│ JWT auth (signup/login/signout w/ real token revocation) │
│ GET /recommendations ── ALS-served, cold-start fallback │
│ GET /recommendations/summary ── + Claude Haiku explanation (isolated) │
│ GET /items/search, /items/popular ── real title search & browse │
│ POST /admin/reload-model ── hot-reload trigger for the retrain loop │
└─────────────────────────────────────────────────────────────────────────┘
│
▼
┌─────────────────────────────────────────────────────────────────────────┐
│ FRONTEND (React + Vite) — Cloud Run (nginx) │
│ │
│ Login → Signup → Browse/Search/Rate → Recommendations → Profile/Signout │
└─────────────────────────────────────────────────────────────────────────┘


## 4. Model Selection — Comparison and Results

Six architectures were trained and evaluated on the identical temporal
train/test split (80/20 by time — a recommender must predict *future*
preferences from *past* behavior, so the split respects chronological
order rather than a random shuffle).

**Relative improvement over the non-personalized baseline** (the standard way to report ranking quality on a large catalog, since absolute Recall@K naturally stays small as catalog size grows):

| Model | vs. Popularity baseline | Selected for |
|---|---|---|
| Item-KNN | ~13x better (Recall), ~35x better (MAP) | Strongest single-model offline score |
| ALS | ~9x better (Recall), improves further with more data | **Production serving** — far lighter to serve than Item-KNN, and its advantage grows as more data accumulates |
| LightGBM | ~7x better (Recall) after a feature-engineering fix (4.5x improvement from the initial version) | Reranking candidate, pending further feature work |
| Two-Tower (PyTorch) | Diagnosed via direct evidence, documented, and scoped for future improvement | Not selected for this iteration |

**Why ALS was chosen for production over the top-scoring Item-KNN:** Item-KNN needs the full similarity matrix in memory and a live nearest-neighbor search per request; ALS reduces to two small, dense matrices, is dramatically faster and cheaper to serve, and its recall advantage compounds with more data — confirmed directly by re-running the comparison at 3x the data volume, where ALS's relative standing improved. This is a real production tradeoff, not just an offline-metric optimization.

**Every result was investigated with direct evidence before being accepted** — real database queries, feature-importance inspection, and rank-position checks on actual held-out predictions, not just a single number taken at face value. The full diagnostic process for all six models, including the LightGBM feature-engineering fix and the Two-Tower generalization analysis, is documented in [`docs/eda_notes.md`](docs/eda_notes.md).

## 5. Technology Stack

**Data & ML:** Python, pandas, PyArrow, Pandera, ftfy, PostgreSQL, dbt, Apache Airflow, scikit-learn, implicit (ALS), LightGBM, PyTorch, MLflow, joblib

**Backend:** FastAPI, SQLAlchemy, psycopg2, python-jose (JWT), passlib/bcrypt, Anthropic API (Claude Haiku)

**Frontend:** React 18, Vite, React Router, Axios, nginx

**Infrastructure:** Docker, Docker Compose, Google Cloud Platform (Cloud Run, Cloud SQL, Artifact Registry, Cloud Build)

## 6. Repository Structure

amazon-recs/
├── src/
│ ├── data/ Ingestion, Pandera validation, preprocessing, DB loaders
│ ├── models/ 6-model suite (als_model, lgbm_ranker, two_tower, etc.),
│ │ evaluation metrics, retrain_als.py (the closed-loop script)
│ ├── api/ FastAPI app — auth, recommendations, admin reload endpoint
│ ├── auth/ JWT auth (hashing, token issue/decode/revocation)
│ └── explain/ Claude Haiku explanation layer
├── frontend/ React app (login, signup, browse/search, recommendations, profile)
├── dags/ Airflow DAGs — amazon_recs_pipeline.py (8-task data pipeline),
│ retrain_als_dag.py (2-task hourly retraining loop)
├── amazon_recs_dbt/ dbt project — staging models, fact/dim marts, SCD2 snapshot
├── sql/analytics/ Hand-written analytical SQL (window functions, tuning notes)
├── docker/ Dockerfiles (backend, frontend, Airflow), Compose, nginx
├── screenshots/ Live deployment screenshots
├── docs/eda_notes.md 37 documented engineering findings
└── cloudbuild.yaml GCP remote build config


## 7. Closed-Loop MLOps Design

┌────────────┐ ┌──────────────┐ ┌───────────────────┐ ┌──────────────────┐
│ User rates │────►│ app_ratings │────►│ Airflow: hourly │────►│ POST /admin/ │
│ a movie │ │ (Postgres) │ │ retrain_als task │ │ reload-model │
│ in the app │ │ │ │ (combines 7.4M │ │ (hot-reload, no │
└────────────┘ └──────────────┘ │ historical + live) │ │ server restart) │
└───────────────────┘ └──────────────────┘


**Verified end-to-end, not just built:** a real test account was confirmed to receive only cold-start fallback recommendations before any rating activity; after rating movies, the fallback persisted (proving the loop is not automatic without the retrain step); after running `retrain_als.py` and calling `/admin/reload-model`, the same account's `/recommendations` response flipped from `used_cold_start_fallback: true` to `false`, with genuinely different, personalized results.

Getting this working inside Airflow required resolving six distinct issues in sequence — missing OS-level shared libraries (`implicit`'s Cython extensions need `libgomp1`, a system package, not a pip package), an unnecessary `mlflow` dependency coupling (fixed by extracting `ALSRecommender` into its own lightweight module), Dockerfile syntax issues from escaping across two layers of shell quoting, and a Docker volume mount gap where a model retrained inside the container was invisible to the host-run server. Full diagnostic log: Finding 32 in [`docs/eda_notes.md`](docs/eda_notes.md).

## 8. Every Threshold and Parameter, and Why

### ALS (production model)

| Parameter | Value | Location | Why this value |
|---|---|---|---|
| `factors` | 64 | `src/models/als_model.py` | Standard mid-size embedding dimension for implicit-feedback MF — large enough to capture real latent structure across 198K items without excessive training cost |
| `regularization` | 0.01 | `src/models/als_model.py` | Light regularization appropriate for a large, relatively dense-per-user dataset (7.4M ratings across 657K users) |
| `iterations` | 15 | `src/models/als_model.py` | Confirmed via real training logs to converge within this range on the full dataset (37s wall-clock on the full 7.4M-row retrain) |
| Confidence weighting | `1 + 4 * rating` | `src/models/als_model.py` | Standard implicit-feedback confidence formula — higher explicit ratings are treated as stronger positive signal, not just binary interaction |

### LightGBM Ranker

| Parameter | Value | Location | Why this value |
|---|---|---|---|
| `n_negatives` | 4 | `src/models/lgbm_ranker.py` | Standard negative-sampling ratio for implicit learning-to-rank |
| Over-fetch multiplier (title filtering) | 10x, capped at 500 | `src/api/main.py` | Empirically sized: a real account's top-30 ALS candidates were only 13% titled — far below the catalog-wide average — so a naive 3x margin under-delivered. 10x was sized from the observed shortfall plus a safety margin. |

### Data & Deployment

| Parameter | Value | Location | Why this value |
|---|---|---|---|
| Retraining schedule | `@hourly` | `dags/retrain_als_dag.py` | Frequent enough to reflect recent user activity, infrequent enough that a 37-second retrain has negligible resource cost |
| Cloud SQL tier | `db-f1-micro`, Enterprise edition | `gcloud sql instances create` | Smallest tier sufficient for current traffic; required explicit `--edition=ENTERPRISE` after a real deployment failure — PostgreSQL 16+ now defaults to Enterprise Plus, which doesn't support this tier size |
| Cloud Run memory (backend) | 1Gi | `gcloud run deploy` | Sized for the 338MB ALS model file plus Python/ML library overhead loaded at startup |
| DB connection (Cloud Run) | Unix socket via `/cloudsql/...` | `src/data/db_models.py` | Cloud Run's native Cloud SQL connector; required a fix after a naive host:port URL string broke on the socket path's embedded colons — traced via Cloud Run logs showing psycopg2 silently falling back to its own default socket path |

Every value above was chosen for a stated reason, and several were **changed after a real failure was observed** (Cloud SQL edition error, Cloud Run startup failure, title-filtering under-fetch) — consistent with the debugging history documented throughout `docs/eda_notes.md`.

## 9. How to Run Locally

```bash
git clone https://github.com/AddankiVeerababu/amazon-recs.git
cd amazon-recs
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt -r requirements-ml.txt -r requirements-backend.txt
```

Create a `.env` file in the project root:

ANTHROPIC_API_KEY=your-key
JWT_SECRET_KEY=your-secret


Start local infrastructure:
```bash
docker compose -f docker/docker-compose.yml up -d
```

Run the data pipeline:
```bash
python -m src.data.ingest
python -m src.data.validate
python -m src.data.preprocess
python -c "from src.data.load_to_postgres import load_dim_movie, load_dim_user, load_fact_ratings; load_dim_movie(); load_dim_user(); load_fact_ratings()"
```

Train and serve:
```bash
python -m src.models.train_final_model
python -m src.models.train_popularity_fallback
uvicorn src.api.main:app --reload
```

Run the frontend (separate terminal):
```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

## 10. Screenshots

### Signup — live GCP deployment
Real account creation against the live Cloud SQL database.
![Signup](screenshots/01_signup_live.png)

### Search & Rate
Real full-text search (`/items/search`) against a 748K-item catalog, live star ratings persisted per user.
![Search and Rate](screenshots/02_search_and_rate.png)

### Personalized Recommendations — the live ALS model
After rating several Batman titles, the model surfaces character-driven dramas, and the Claude Haiku explanation correctly reasons about the taste pattern: *"strong preference for Batman films... pivoted toward quality dramatic content... diverge from the superhero action."*
![Personalized Recommendations](screenshots/03_recommendations_personalized.png)

### Profile & Sign Out
JWT token revocation confirmed end to end — a signed-out token is rejected with 401 on the next request.
![Profile](screenshots/04_profile_signout.png)

## 11. Honest Limitations

Every limitation found during development is documented in full, with root cause, in [`docs/eda_notes.md`](docs/eda_notes.md) (37 findings total). Highlights:

- **LLM feature depends on a live API key.** If `ANTHROPIC_API_KEY` expires, is revoked, or runs out of quota, `/recommendations/summary` returns a 500 error. This is isolated to a single endpoint — auth, browse, search, rate, and plain `/recommendations` are entirely unaffected, since the LLM call is never on the critical path for the actual recommendation decision (by design — see Section 7).
- **Automated retraining runs locally only**, not deployed to GCP. A managed or self-hosted Airflow deployment on GCP was consciously scoped out — the retraining loop is fully built and verified working (Finding 32), just not scheduled in the cloud environment.
- **Model hyperparameters were not extensively tuned.** Defaults were used throughout, documented as future work.
- **~42% of catalog items have no title** in the source Amazon metadata. Recommendation and fallback logic explicitly filter for titled items so the UI never shows a raw product ID to a user.
- **Two-Tower underperforms at this data scale** — diagnosed with direct evidence (Section 4), not silently tuned until a better number appeared.
- **No CI/CD pipeline** — deployment is manual via `gcloud` and Cloud Build.
- **Single environment** — no staging/production split.

Every fix in this codebase traces back to a real, reproduced issue diagnosed with real evidence — database queries, log inspection, feature-importance dumps — not a hypothetical one.

## 12. Live Demo Status

The live demo depends on (1) a valid `ANTHROPIC_API_KEY` for the GenAI explanation feature, and (2) active GCP billing on the `amazon-recs-app` project. If either lapses, the frontend and most endpoints will continue to work; only `/recommendations/summary`'s explanation text would be affected by an expired API key, and the full live demo would go offline if GCP credits are exhausted. The code, screenshots, and local setup instructions above remain fully valid regardless of the live demo's current status.

---

**Built end to end, including real debugging of real issues surfaced through actual testing:** a numpy `ndarray` vs. `list` bug that silently broke a feature for 100% of rows, a Postgres port conflict between Docker and a native Windows install, a bash operator-precedence bug that broke Airflow's startup sequence, a PowerShell encoding bug that corrupted a Unicode character, and a Cloud SQL Unix socket path that broke a naive database connection string. Each is documented with root cause in `docs/eda_notes.md`.
