"""
CineMatch/Amazon Recs API.

Endpoints:
  POST /auth/signup       -> create account
  POST /auth/login        -> returns JWT
  POST /auth/signout      -> revokes the current token
  POST /ratings            -> rate a movie (auth required)
  GET  /recommendations    -> personalized recs from the trained ALS model
  GET  /recommendations/summary -> above + Claude Haiku explanation
"""
import os
import json
import logging
from pathlib import Path

import joblib
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer
from pydantic import BaseModel, EmailStr
from sqlalchemy.orm import Session

load_dotenv()

from src.auth.jwt_auth import create_access_token, decode_access_token, hash_password, verify_password
from src.data.db_models import AppRating, RevokedToken, User, get_db, init_db, engine
from sqlalchemy import text
from src.explain.llm_explainer import summarize_recommendations

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Amazon Recs API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tightened before production deploy
    allow_methods=["*"],
    allow_headers=["*"],
)

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="auth/login")

MODEL_PATH = Path("models/als_production.joblib")
FALLBACK_PATH = Path("models/popularity_fallback.json")
_model = None
_fallback_items = []


@app.on_event("startup")
def startup():
    init_db()
    load_model_and_fallback()


def load_model_and_fallback():
    """Loads the model + fallback into memory. Called on startup AND on
    demand via /admin/reload-model, so a retrained model can be picked
    up without a full server restart -- closes the retrain -> serve
    loop end to end."""
    global _model, _fallback_items
    if MODEL_PATH.exists():
        _model = joblib.load(MODEL_PATH)
        logger.info("Loaded production ALS model")
    else:
        logger.warning("No trained model found at %s -- /recommendations will 503", MODEL_PATH)

    if FALLBACK_PATH.exists():
        with open(FALLBACK_PATH) as f:
            _fallback_items = json.load(f)
        logger.info("Loaded %d popularity fallback items for cold-start users", len(_fallback_items))
    else:
        logger.warning("No fallback file found at %s -- cold-start users will get 404", FALLBACK_PATH)


@app.post("/admin/reload-model")
def reload_model():
    """Hot-reloads the model from disk without restarting the server.
    Intended to be called after src.models.retrain_als finishes -- in a
    real production setup this would be triggered automatically by the
    Airflow retraining DAG task, not called manually."""
    load_model_and_fallback()
    return {"message": "Model reloaded", "model_loaded": _model is not None}



def get_titled_recommendations(user_id: str, k: int, exclude: set) -> list:
    """
    Requests recommendations from ALS, over-fetching candidates and
    filtering out items with no title in dim_movie, so the API never
    returns raw ASINs for real personalized recommendations -- the
    same principle already applied to the popularity fallback list
    (Finding 28), extended here to ALS output too (Finding 33).
    Over-fetches 3x k as a simple, sufficient margin given ~58% of
    the catalog has real titles (Finding 4/7/28 -- 434,222 / 748,224).
    """
    # Over-fetch multiplier of 10x, not 3x -- verified empirically that
    # a real user's top ALS candidates can have a much lower titled-rate
    # (13% observed for one real account: 4/30 titled) than the 58%
    # catalog-wide average (Finding 4/7/28), since top-ranked candidates
    # are not a random catalog sample. Capped at 500 to avoid an
    # unbounded request if a user's candidates are even more title-sparse.
    raw_recs = _model.recommend(user_id, k=min(k * 10, 500), exclude=exclude)
    if not raw_recs:
        return []
    titles = get_titles_for_asins(raw_recs)
    titled_only = [asin for asin in raw_recs if titles[asin] != asin]
    return titled_only[:k]


def get_titles_for_asins(asins: list) -> dict:
    """
    Look up real movie titles for a list of ASINs from dim_movie.
    Returns a dict mapping asin -> title, falling back to the raw ASIN
    itself if no title is found (e.g. a genuinely missing/null title in
    the source data -- Finding 4/7 documented ~42% title nulls).
    """
    if not asins:
        return {}
    with engine.connect() as conn:
        result = conn.execute(
            text("SELECT parent_asin, title FROM dim_movie WHERE parent_asin = ANY(:asins)"),
            {"asins": asins},
        )
        title_map = {row[0]: row[1] for row in result if row[1]}
    return {asin: title_map.get(asin, asin) for asin in asins}

# ---------- schemas ----------

class SignupRequest(BaseModel):
    email: EmailStr
    password: str


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class RatingRequest(BaseModel):
    parent_asin: str
    rating: float


# ---------- auth dependency ----------

def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)) -> User:
    if db.query(RevokedToken).filter(RevokedToken.token == token).first():
        raise HTTPException(status_code=401, detail="Token has been revoked (signed out)")

    payload = decode_access_token(token)
    if payload is None:
        raise HTTPException(status_code=401, detail="Invalid or expired token")

    user = db.query(User).filter(User.id == int(payload["sub"])).first()
    if user is None:
        raise HTTPException(status_code=401, detail="User not found")
    return user


# ---------- auth endpoints ----------

@app.post("/auth/signup", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def signup(req: SignupRequest, db: Session = Depends(get_db)):
    if db.query(User).filter(User.email == req.email).first():
        raise HTTPException(status_code=400, detail="Email already registered")

    user = User(email=req.email, hashed_password=hash_password(req.password))
    db.add(user)
    db.commit()
    db.refresh(user)

    token = create_access_token({"sub": str(user.id)})
    return TokenResponse(access_token=token)


@app.post("/auth/login", response_model=TokenResponse)
def login(req: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == req.email).first()
    if not user or not verify_password(req.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Incorrect email or password")

    token = create_access_token({"sub": str(user.id)})
    return TokenResponse(access_token=token)


@app.post("/auth/signout")
def signout(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)):
    db.add(RevokedToken(token=token))
    db.commit()
    return {"message": "Signed out successfully"}


# ---------- ratings + recommendations ----------

@app.post("/ratings", status_code=status.HTTP_201_CREATED)
def rate_item(req: RatingRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rating = AppRating(user_id=user.id, parent_asin=req.parent_asin, rating=req.rating)
    db.add(rating)
    db.commit()
    return {"message": "Rating saved"}


@app.get("/recommendations")
def get_recommendations(k: int = 10, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    seen = {r.parent_asin for r in db.query(AppRating).filter(AppRating.user_id == user.id).all()}
    # NOTE: the ALS model was trained on the historical dataset''s user
    # IDs, not on app_users. A genuinely new signed-up user has no ALS
    # embedding yet -- this is the real, honest cold-start limitation
    # of ALS discussed in Finding 23, now visible in the live API too.
    recs = get_titled_recommendations(str(user.id), k=k, exclude=seen)
    used_fallback = False
    if not recs:
        # Cold-start: this user has no ALS embedding (new signup, or a
        # historical user ID ALS never trained on). Fall back to a
        # popularity-based list rather than a dead-end error -- a
        # real, standard production pattern, not a workaround.
        recs = [item for item in _fallback_items if item not in seen][:k]
        used_fallback = True
        logger.info("Cold-start fallback used for user_id=%s", user.id)

    if not recs:
        raise HTTPException(status_code=404, detail="No recommendations available")

    titles = get_titles_for_asins(recs)
    return {
        "recommended_parent_asins": recs,
        "recommended_titles": [titles[a] for a in recs],
        "used_cold_start_fallback": used_fallback,
    }


@app.get("/recommendations/summary")
def get_recommendation_summary(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    ratings = db.query(AppRating).filter(AppRating.user_id == user.id).order_by(AppRating.rating.desc()).limit(10).all()
    liked = [r.parent_asin for r in ratings]

    seen = {r.parent_asin for r in ratings}
    recs = get_titled_recommendations(str(user.id), k=10, exclude=seen)
    used_fallback = False
    if not recs:
        # Same cold-start fallback as /recommendations -- see Finding 26
        # for how this function was originally missed when the fallback
        # was first added, caught via a live browser test, not review.
        recs = [item for item in _fallback_items if item not in seen][:10]
        used_fallback = True
        logger.info("Cold-start fallback used in summary endpoint for user_id=%s", user.id)

    if not recs:
        raise HTTPException(status_code=404, detail="No recommendations available")

    titles = get_titles_for_asins(recs)
    liked_titles = get_titles_for_asins(liked)
    # Use real titles in the LLM prompt too, when available -- gives
    # Claude Haiku actual movie names to reference instead of opaque
    # ASINs, producing a more genuinely useful explanation.
    summary = summarize_recommendations(
        [liked_titles[a] for a in liked], [titles[a] for a in recs]
    )
    return {
        "summary": summary,
        "recommended_parent_asins": recs,
        "recommended_titles": [titles[a] for a in recs],
        "used_cold_start_fallback": used_fallback,
    }


@app.get("/items/titles")
def get_item_titles(asins: str):
    """asins: comma-separated ASIN list, e.g. ?asins=B00ZVS46AG,B016Q1N8FK"""
    asin_list = [a.strip() for a in asins.split(",") if a.strip()]
    titles = get_titles_for_asins(asin_list)
    return {"titles": titles}


@app.get("/items/search")
def search_items(q: str, limit: int = 20):
    """Search real movie titles by substring match. Added after real
    user feedback that a fixed 6-item browse list left users with
    nothing to rate if they had not seen any of those specific titles
    -- see Finding 30."""
    if not q or len(q.strip()) < 2:
        return {"items": []}
    with engine.connect() as conn:
        result = conn.execute(
            text(
                "SELECT parent_asin, title FROM dim_movie "
                "WHERE title ILIKE :query AND title IS NOT NULL "
                "ORDER BY rating_number DESC NULLS LAST LIMIT :limit"
            ),
            {"query": f"%{q.strip()}%", "limit": limit},
        )
        items = [{"parent_asin": row[0], "title": row[1]} for row in result]
    return {"items": items}


@app.get("/items/popular")
def get_popular_items(limit: int = 50):
    """Real browsable catalog of popular, titled movies -- replaces the
    earlier fixed 6-item hardcoded list (Finding 30)."""
    with engine.connect() as conn:
        result = conn.execute(
            text(
                "SELECT parent_asin, title FROM dim_movie "
                "WHERE title IS NOT NULL AND num_genres > 0 "
                "ORDER BY rating_number DESC NULLS LAST LIMIT :limit"
            ),
            {"limit": limit},
        )
        items = [{"parent_asin": row[0], "title": row[1]} for row in result]
    return {"items": items}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None}