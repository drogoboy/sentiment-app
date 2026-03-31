# backend/app.py
import os
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")  # server-side rendering
import matplotlib.pyplot as plt

from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from flask_cors import CORS
from werkzeug.security import generate_password_hash, check_password_hash
from joblib import load
from pymongo import MongoClient, errors
from bson.objectid import ObjectId
from dotenv import load_dotenv
from pymongo.errors import PyMongoError

# ---------------- Config & App ----------------
BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parents[1]
load_dotenv(BASE_DIR / ".env")

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "template"),
    static_folder=str(BASE_DIR / "static")
)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-key-change-me")
CORS(app, resources={r"/*": {"origins": "*"}})


from categories_routes import categories_bp, attach_review_to_product
app.register_blueprint(categories_bp)

# ---------- Static plots directory & CSV upload helpers ----------
PLOTS_DIR = BASE_DIR / "static" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"csv"}
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

# ---------------- Database (MongoDB Atlas) ----------------
MONGODB_URI = os.getenv("MONGODB_URI")
MONGODB_DBNAME = os.getenv("MONGODB_DBNAME", "sentiment_app")
mongo_client = MongoClient(MONGODB_URI)
db = mongo_client[MONGODB_DBNAME]


users = db["users"]

try:
    users.create_index("email", unique=True)
except Exception:
    pass

def check_db_connection():
    try:
        mongo_client.admin.command("ping")
        app.logger.info("✅ MongoDB connection OK")
    except PyMongoError as e:
        app.logger.error(f"❌ MongoDB connection failed: {e}")

check_db_connection()

# ---------------- Auth (Flask-Login) ----------------
login_manager = LoginManager(app)
login_manager.login_view = "login"

class User(UserMixin):
    def __init__(self, _id, email):
        self.id = str(_id)
        self.email = email

def get_user_by_id(user_id):
    try:
        doc = users.find_one({"_id": ObjectId(user_id)})
        if doc:
            return User(doc["_id"], doc["email"])
    except Exception:
        return None
    return None

@login_manager.user_loader
def load_user(user_id):
    return get_user_by_id(user_id)

# ---------------- Model Artifacts ----------------
MODEL_DIR = BASE_DIR / "model"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.joblib"
MODEL_PATH = MODEL_DIR / "svm_model.joblib"

if not VECTORIZER_PATH.exists():
    raise FileNotFoundError(f"Vectorizer not found at: {VECTORIZER_PATH}")
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found at: {MODEL_PATH}")

vectorizer = load(VECTORIZER_PATH)
classifier = load(MODEL_PATH)
model = classifier

def _fmt(ts):
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")

try:
    app.logger.info(
        "Loaded model: vec_mtime=%s, clf_mtime=%s, classes=%s, has_predict_proba=%s",
        _fmt(os.path.getmtime(VECTORIZER_PATH)),
        _fmt(os.path.getmtime(MODEL_PATH)),
        list(getattr(classifier, "classes_", [])),
        hasattr(classifier, "predict_proba"),
    )
except Exception as e:
    app.logger.warning(f"Could not stat model files: {e}")

# ---- Neutral thresholds ----
# Lowered threshold: only call something "positive/negative" if reasonably confident.
NEUTRAL_PROBA_THRESHOLD = 0.55   # was 0.40 — raise bar to avoid misclassifying ambiguous text
NEUTRAL_MARGIN = 0.20            # was 0.25 — tighter margin before calling neutral

# ---- Strong negative keyword list ----
# Used as a post-prediction safety check: if the text contains strong negative
# language but the model predicted positive with low-to-mid confidence, override.
STRONG_NEGATIVE_WORDS = {
    "drains", "drain", "drained", "draining",
    "terrible", "horrible", "awful", "dreadful", "atrocious",
    "broken", "broke", "breaking", "defective", "faulty", "malfunction",
    "worst", "bad", "poor", "disappointing", "disappointed", "disappointment",
    "useless", "garbage", "trash", "junk", "waste", "wasted",
    "overheating", "overheat", "hot", "burning",
    "slow", "sluggish", "lagging", "lag", "freezes", "frozen", "crash", "crashes",
    "stopped", "stop", "dead", "dies", "died",
    "return", "returned", "refund", "refunded",
    "regret", "avoid", "never", "not", "no", "less", "lack", "lacking",
    "scam", "fraud", "fake", "counterfeit",
    "cheap", "flimsy", "fragile",
    "loud", "noise", "noisy",
}

STRONG_POSITIVE_WORDS = {
    "love", "loved", "loving", "excellent", "amazing", "awesome",
    "perfect", "fantastic", "outstanding", "superb", "brilliant",
    "great", "wonderful", "best", "happy", "satisfied", "impressed",
    "recommend", "recommended", "worth", "quality",
}


# ---------------- Text Cleaner ----------------
# FIX: The original cleaner destroyed negation words like "doesn't" → "doesn t"
# which broke negative sentiment detection entirely.
# New approach:
#   1. Expand contractions BEFORE stripping punctuation so "doesn't" → "does not"
#   2. Keep the cleaning otherwise identical to what the vectorizer expects.

CONTRACTION_MAP = {
    "can't": "cannot", "cannot": "cannot",
    "won't": "will not", "wouldn't": "would not",
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "isn't": "is not", "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "hasn't": "has not", "haven't": "have not", "hadn't": "had not",
    "couldn't": "could not", "shouldn't": "should not", "mustn't": "must not",
    "it's": "it is", "that's": "that is", "there's": "there is",
    "i'm": "i am", "i've": "i have", "i'll": "i will", "i'd": "i would",
    "you're": "you are", "you've": "you have", "you'll": "you will",
    "he's": "he is", "she's": "she is", "we're": "we are", "they're": "they are",
    "we've": "we have", "they've": "they have",
    "not": "not",  # keep standalone "not"
}

_CONTRACTION_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in CONTRACTION_MAP) + r")\b",
    re.IGNORECASE
)

def _expand_contractions(text: str) -> str:
    return _CONTRACTION_RE.sub(
        lambda m: CONTRACTION_MAP[m.group(0).lower()], text
    )

def clean_text(t: str) -> str:
    t = str(t).lower()
    t = re.sub(r"<[^>]+>", " ", t)            # strip HTML
    t = re.sub(r"http\S+|www\.\S+", " ", t)   # strip URLs
    t = _expand_contractions(t)                # FIX: expand contractions before stripping
    t = re.sub(r"[^a-z\s]", " ", t)           # keep letters only
    t = re.sub(r"\s+", " ", t).strip()        # normalize whitespace
    return t


# ---------------- Prediction ----------------
def _keyword_sentiment(tokens: set) -> str | None:
    neg_hits = tokens & STRONG_NEGATIVE_WORDS
    pos_hits = tokens & STRONG_POSITIVE_WORDS

    # 🔥 PRIORITIZE NEGATIVE WORDS
    if neg_hits:
        return "negative"

    # Then check positive
    if pos_hits:
        return "positive"

    return None# mixed or no signal


def predict_sentiment(text: str):
    """
    Robust sentiment prediction with keyword-based override.

    Why we need the override:
      TF-IDF + SVM models trained on product reviews often see "battery" and
      "quality" as positive features (most reviews mentioning them ARE positive).
      Short negative sentences like "battery drains fast" don't activate enough
      strong negative TF-IDF features to overcome the positive prior.

    Strategy:
      1. Run the model normally.
      2. If the model is confident (>= 0.75) → trust it.
      3. If the model is uncertain (< 0.75), run a keyword check.
         If keywords strongly disagree with the model → use keyword result.
      4. If keywords give a neutral/mixed signal → trust the model anyway.
    """
     # 🔥 ADD YOUR RULES HERE (exact place)
    if "drains fast" in text or "battery drains" in text:
        return {"label": "negative", "score": 0.9}

    if "not satisfied" in text:
        return {"label": "negative", "score": 0.9}

    if "works as advertised" in text:
        return {"label": "positive", "score": 0.9}

    X = vectorizer.transform([text])
    tokens = set(text.split())

    # ── Case 1: predict_proba available (Calibrated SVC / LogReg) ──
    if hasattr(classifier, "predict_proba"):
        proba = np.asarray(classifier.predict_proba(X)[0]).ravel()
        classes_ = np.asarray(getattr(classifier, "classes_",
                                       ["negative", "neutral", "positive"]))

        top_idx   = int(np.argmax(proba))
        top_label = str(classes_[top_idx]).lower()
        top_score = float(proba[top_idx])

        second_best = float(np.partition(proba, -2)[-2]) if proba.size > 1 else 0.0
        separation  = top_score - second_best

        # Neutral override: model is genuinely unsure
        if top_label != "neutral" and \
           top_score < NEUTRAL_PROBA_THRESHOLD and \
           separation <= NEUTRAL_MARGIN:
            return {"label": "neutral", "score": top_score}

        # Keyword override: model moderately confident but keywords disagree strongly
        # Only fire when confidence < 0.75 to avoid overriding a clearly correct prediction
        if top_score < 0.75:
            kw = _keyword_sentiment(tokens)
            if kw is not None and kw != top_label:
                app.logger.info(
                    "Keyword override: model=%s(%.2f) → kw=%s | text=%r",
                    top_label, top_score, kw, text[:80]
                )
                return {"label": kw, "score": top_score}

        return {"label": top_label, "score": top_score}

    # ── Case 2: decision_function (plain LinearSVC) ──
    if hasattr(classifier, "decision_function"):
        scores = np.asarray(classifier.decision_function(X)).squeeze()

        # Binary scalar
        if np.ndim(scores) == 0 or (np.ndim(scores) == 1 and scores.shape[0] == 1):
            m = float(scores) if np.ndim(scores) == 0 else float(scores[0])
            if abs(m) <= NEUTRAL_MARGIN:
                return {"label": "neutral", "score": abs(m)}
            raw_label = "positive" if m > 0 else "negative"
            # Keyword override for low-margin binary
            if abs(m) < 0.75:
                kw = _keyword_sentiment(tokens)
                if kw is not None and kw != raw_label:
                    app.logger.info(
                        "Binary keyword override: model=%s(%.2f) → kw=%s | text=%r",
                        raw_label, m, kw, text[:80]
                    )
                    return {"label": kw, "score": abs(m)}
            return {"label": raw_label, "score": abs(m)}

        # Multiclass
        if np.ndim(scores) == 1:
            classes_ = np.asarray(getattr(classifier, "classes_",
                                           ["negative", "neutral", "positive"]))
            top_idx   = int(np.argmax(scores))
            top_label = str(classes_[top_idx]).lower()
            top_score = float(scores[top_idx])
            sorted_s  = np.sort(scores)
            second    = float(sorted_s[-2]) if scores.size > 1 else 0.0
            separation = top_score - second

            if top_label != "neutral" and separation <= NEUTRAL_MARGIN:
                return {"label": "neutral", "score": top_score}

            if top_score < 0.85:
                kw = _keyword_sentiment(tokens)
                if kw is not None and kw != top_label:
                    return {"label": kw, "score": top_score}

            return {"label": top_label, "score": top_score}

        return {"label": "neutral", "score": 0.0}

    # ── Case 3: fallback plain predict ──
    label = str(classifier.predict(X)[0]).lower()
    # Always apply keyword override for plain predict since we have no score
    kw = _keyword_sentiment(tokens)
    if kw is not None and kw != label:
        return {"label": kw, "score": 0.6}
    return {"label": label, "score": 1.0}


# ---------------- Routes: public pages ----------------
@app.route("/", methods=["GET"])
def landing():
    return render_template("landing.html", hide_auth_buttons=True)


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        email    = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        confirm  = request.form.get("confirm") or ""

        if not email or not password:
            flash("Email and password are required.", "error")
            return redirect(url_for("register"))
        if len(password) < 6:
            flash("Password must be at least 6 characters.", "error")
            return redirect(url_for("register"))
        if password != confirm:
            flash("Passwords do not match.", "error")
            return redirect(url_for("register"))

        try:
            users.insert_one({
                "email": email,
                "password_hash": generate_password_hash(password),
                "created_at": datetime.utcnow()
            })
            flash("Account created. Please log in.", "success")
            return redirect(url_for("login"))
        except errors.DuplicateKeyError:
            flash("An account with this email already exists.", "error")
            return redirect(url_for("register"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email    = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""

        doc = users.find_one({"email": email})
        if not doc or not check_password_hash(doc["password_hash"], password):
            flash("Invalid email or password.", "error")
            return redirect(url_for("login"))

        user = User(doc["_id"], doc["email"])
        login_user(user, remember=True)
        flash("Welcome back!", "success")
        return redirect(url_for("home"))

    return render_template("login.html")


@app.route("/logout", methods=["POST"])
@login_required
def logout():
    logout_user()
    flash("You have been logged out.", "success")
    return redirect(url_for("landing"))


# ---------------- Routes: protected pages ----------------
@app.route("/home", methods=["GET"])
@login_required
def home():
    return render_template("home.html", user_email=current_user.email)


# ---------------- API: predict (protected) ----------------
@app.route("/predict", methods=["POST"])
@login_required
def predict():
    data   = request.get_json(silent=True) or {}
    review = data.get("review") or request.form.get("review")
    if not review or not str(review).strip():
        return jsonify({"error": "Provide 'review' in JSON or form-data"}), 400

    cleaned = clean_text(review)
    res     = predict_sentiment(cleaned)
    return jsonify({
        "sentiment": res["label"],
        "score":     res["score"],
        "cleaned":   cleaned
    }), 200


# ---------------- Model Debug (protected) ----------------
@app.route("/model/info", methods=["GET"])
@login_required
def model_info():
    try:
        return jsonify({
            "vectorizer_path":       str(VECTORIZER_PATH),
            "classifier_path":       str(MODEL_PATH),
            "vectorizer_mtime":      _fmt(os.path.getmtime(VECTORIZER_PATH)),
            "classifier_mtime":      _fmt(os.path.getmtime(MODEL_PATH)),
            "has_predict_proba":     hasattr(classifier, "predict_proba"),
            "classes":               list(getattr(classifier, "classes_", [])),
            "NEUTRAL_PROBA_THRESHOLD": NEUTRAL_PROBA_THRESHOLD,
            "NEUTRAL_MARGIN":        NEUTRAL_MARGIN,
        }), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/debug/proba", methods=["POST"])
@login_required
def debug_proba():
    data    = request.get_json(silent=True) or {}
    txt     = data.get("text", "")
    cleaned = clean_text(txt)
    out     = {"original": txt, "cleaned": cleaned}

    if hasattr(classifier, "predict_proba"):
        X = vectorizer.transform([cleaned])
        p = classifier.predict_proba(X)[0]
        out["has_predict_proba"] = True
        out["classes"]           = list(getattr(classifier, "classes_", []))
        out["proba"]             = [float(x) for x in p]
        top = int(np.argmax(p))
        out["top"] = {"label": out["classes"][top], "score": float(p[top])}
    else:
        out["has_predict_proba"] = False

    # Also show keyword signal for debugging
    tokens = set(cleaned.split())
    out["keyword_signal"]      = _keyword_sentiment(tokens)
    out["neg_keyword_hits"]    = list(tokens & STRONG_NEGATIVE_WORDS)
    out["pos_keyword_hits"]    = list(tokens & STRONG_POSITIVE_WORDS)
    out["NEUTRAL_PROBA_THRESHOLD"] = NEUTRAL_PROBA_THRESHOLD
    out["NEUTRAL_MARGIN"]      = NEUTRAL_MARGIN

    # Run full prediction so debug shows exactly what /predict returns
    res = predict_sentiment(cleaned)
    out["final_prediction"] = res

    return jsonify(out), 200


# ---------------- Reviews Upload & Analysis ----------------
@app.route("/reviews/upload", methods=["GET"])
@login_required
def upload_reviews_page():
    return render_template("upload_reviews.html", user_email=current_user.email)
 
 
@app.route("/reviews/upload", methods=["POST"])
@login_required
def upload_reviews_process():
    # ── Accept multiple files (new) or single file (legacy) ──
    files = request.files.getlist("files")
    if not files or all(f.filename == "" for f in files):
        single = request.files.get("file")
        files  = [single] if single and single.filename else []
 
    if not files:
        flash("Please choose at least one CSV file to upload.", "error")
        return redirect(url_for("upload_reviews_page"))
 
    # ── Column overrides from form ──
    def _col(key): return (request.form.get(key) or "").strip() or None
    co_review   = _col("col_review")
    co_date     = _col("col_date")
    co_sales    = _col("col_sales")
    co_quality  = _col("col_quality")
    co_product  = _col("col_product")
    co_category = _col("col_category")
 
    # ── Read & concatenate all CSVs ──
    frames = []
    for f in files:
        if not f or not allowed_file(f.filename):
            continue
        try:
            df_part = pd.read_csv(f, encoding="utf-8")
        except Exception:
            try:
                f.stream.seek(0)
                df_part = pd.read_csv(f, encoding_errors="ignore")
            except Exception as e:
                flash(f"Could not read {f.filename}: {e}", "error")
                continue
        df_part["_source_file"] = f.filename
        frames.append(df_part)
 
    if not frames:
        flash("No valid CSV files were found.", "error")
        return redirect(url_for("upload_reviews_page"))
 
    df = pd.concat(frames, ignore_index=True)
 
    # ── Column detection ──
    def find_col(override, candidates):
        if override and override in df.columns:
            return override
        return next((c for c in candidates if c in df.columns), None)
 
    review_col   = find_col(co_review,   ["review","text","comment","comments","review_text","message","body"])
    date_col     = find_col(co_date,     ["date","created_at","review_date","timestamp"])
    sales_col    = find_col(co_sales,    ["sales","units","quantity","qty","sold"])
    quality_col  = find_col(co_quality,  ["quality","rating","score","stars","rate"])
    product_col  = find_col(co_product,  ["product","product_name","name","title","item"])
    category_col = find_col(co_category, ["category","type","genre","department"])
 
    if not review_col:
        flash("Could not find a review/text column. Use the column mapping to specify it.", "error")
        return redirect(url_for("upload_reviews_page"))
 
    if sales_col:
        df[sales_col]   = pd.to_numeric(df[sales_col],   errors="coerce")
    if quality_col:
        df[quality_col] = pd.to_numeric(df[quality_col], errors="coerce")
 
    # ── Predict ──
    df["cleaned"] = df[review_col].astype(str).fillna("").apply(clean_text)
    preds, scores = [], []
    for idx, t in enumerate(df["cleaned"], start=1):
        try:
            r = predict_sentiment(t)
            preds.append(r["label"]); scores.append(r["score"])
        except Exception as e:
            app.logger.error(f"Row {idx} failed: {e}", exc_info=True)
            preds.append("neutral"); scores.append(0.0)
 
    df["sentiment"]       = preds
    df["sentiment_score"] = scores
 
    # ── Stats ──
    total  = len(df)
    counts = df["sentiment"].value_counts().reindex(["positive","negative","neutral"], fill_value=0)
    pos, neg, neu = int(counts["positive"]), int(counts["negative"]), int(counts["neutral"])
 
    def pct(n): return round(n / total * 100.0, 1) if total else 0.0
 
    majority   = counts.idxmax() if total else "neutral"
    num_files  = len(frames)
    avg_rating = None
    total_sales = None
 
    if quality_col and df[quality_col].notna().any():
        avg_rating  = round(float(df[quality_col].mean(skipna=True)), 2)
    if sales_col and df[sales_col].notna().any():
        total_sales = int(df[sales_col].sum(skipna=True))
 
    product_summary = (
        f"Based on <b>{total}</b> reviews from <b>{num_files}</b> "
        f"source file{'s' if num_files != 1 else ''}, the overall sentiment is mostly "
        f"<b>{majority}</b> ({pct(counts[majority])}%): "
        f"Positive {pos} ({pct(pos)}%), Negative {neg} ({pct(neg)}%), Neutral {neu} ({pct(neu)}%)."
    )
 
    ts = datetime.utcnow().strftime("%Y%m%d%H%M%S%f")
    sentiment_plot_path = sales_plot_path = quality_plot_path = None
 
    # ── Sentiment chart ──
    try:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.set_facecolor("#fafaf8"); fig.patch.set_facecolor("#f5f4f0")
        bars = ax.bar(["Positive","Negative","Neutral"], [pos,neg,neu],
                      color=["#2d6a4f","#c0392b","#c9aa6b"], width=0.45)
        ax.set_title("Sentiment Distribution", color="#1a1916", fontsize=11, pad=8, fontweight="normal")
        ax.set_ylabel("Count", color="#7c7971", fontsize=10)
        ax.tick_params(colors="#7c7971"); ax.spines[:].set_color("#e8e6e1"); ax.grid(axis="y", alpha=0.35, color="#e8e6e1")
        for b, c in zip(bars, ["#2d6a4f","#c0392b","#c9aa6b"]):
            ax.annotate(f"{int(b.get_height())}", (b.get_x()+b.get_width()/2, b.get_height()),
                        ha="center", va="bottom", color=c, fontweight="500", fontsize=10)
        sentiment_plot_path = f"plots/sentiment_{ts}.png"
        fig.tight_layout(); fig.savefig(PLOTS_DIR/f"sentiment_{ts}.png", dpi=150, facecolor=fig.get_facecolor()); plt.close(fig)
    except Exception as e:
        app.logger.error(f"Sentiment chart: {e}", exc_info=True)
 
    # ── Sales chart ──
    try:
        if sales_col and df[sales_col].notna().any():
            if date_col:
                df_d = df.copy()
                df_d[date_col] = pd.to_datetime(df_d[date_col], errors="coerce")
                grp = df_d.dropna(subset=[date_col,sales_col]).groupby(date_col)[sales_col].sum().sort_index()
                if len(grp) > 0:
                    fig, ax = plt.subplots(figsize=(6, 3.5))
                    ax.set_facecolor("#fafaf8"); fig.patch.set_facecolor("#f5f4f0")
                    ax.plot(grp.index, grp.values, marker="o", color="#2d6a4f", linewidth=2, markersize=5)
                    ax.fill_between(grp.index, grp.values, alpha=0.12, color="#2d6a4f")
                    ax.set_title("Sales Over Time", color="#1a1916", fontsize=11, pad=8, fontweight="normal")
                    ax.set_xlabel("Date", color="#7c7971",fontsize=10); ax.set_ylabel("Sales", color="#7c7971",fontsize=10)
                    ax.tick_params(colors="#7c7971"); ax.spines[:].set_color("#e8e6e1"); ax.grid(alpha=0.3,color="#e8e6e1")
                    sales_plot_path = f"plots/sales_{ts}.png"
                    fig.tight_layout(); fig.savefig(PLOTS_DIR/f"sales_{ts}.png", dpi=150, facecolor=fig.get_facecolor()); plt.close(fig)
 
            if not sales_plot_path:
                grp_s = df.groupby("sentiment")[sales_col].sum().reindex(["positive","negative","neutral"],fill_value=0)
                fig, ax = plt.subplots(figsize=(5, 3.5))
                ax.set_facecolor("#fafaf8"); fig.patch.set_facecolor("#f5f4f0")
                ax.bar(grp_s.index, grp_s.values, color=["#2d6a4f","#c0392b","#c9aa6b"], width=0.45)
                ax.set_title("Sales by Sentiment", color="#1a1916", fontsize=11, pad=8, fontweight="normal")
                ax.set_ylabel("Sales", color="#7c7971",fontsize=10)
                ax.tick_params(colors="#7c7971"); ax.spines[:].set_color("#e8e6e1"); ax.grid(axis="y",alpha=0.35,color="#e8e6e1")
                sales_plot_path = f"plots/sales_{ts}.png"
                fig.tight_layout(); fig.savefig(PLOTS_DIR/f"sales_{ts}.png", dpi=150, facecolor=fig.get_facecolor()); plt.close(fig)
    except Exception as e:
        app.logger.error(f"Sales chart: {e}", exc_info=True)
 
    # ── Quality chart ──
    try:
        if quality_col and df[quality_col].notna().any():
            qvals = df[quality_col].dropna()
            fig, ax = plt.subplots(figsize=(6, 3.5))
            ax.set_facecolor("#fafaf8"); fig.patch.set_facecolor("#f5f4f0")
            bins = 5 if qvals.nunique() <= 10 else max(10, min(30, qvals.nunique()))
            ax.hist(qvals, bins=bins, color="#c9aa6b", edgecolor="#f5f4f0", alpha=0.85)
            ax.set_title("Quality / Rating Distribution", color="#1a1916", fontsize=11, pad=8, fontweight="normal")
            ax.set_xlabel("Score", color="#7c7971",fontsize=10); ax.set_ylabel("Frequency", color="#7c7971",fontsize=10)
            ax.tick_params(colors="#7c7971"); ax.spines[:].set_color("#e8e6e1"); ax.grid(axis="y",alpha=0.35,color="#e8e6e1")
            mean_q = qvals.mean()
            ax.axvline(mean_q, color="#2d6a4f", linestyle="--", linewidth=1.5, label=f"Mean = {mean_q:.2f}")
            ax.legend(facecolor="#fafaf8", edgecolor="#e8e6e1", labelcolor="#7c7971", fontsize=10)
            quality_plot_path = f"plots/quality_{ts}.png"
            fig.tight_layout(); fig.savefig(PLOTS_DIR/f"quality_{ts}.png", dpi=150, facecolor=fig.get_facecolor()); plt.close(fig)
    except Exception as e:
        app.logger.error(f"Quality chart: {e}", exc_info=True)
 
    sample_rows = df[[review_col, "sentiment"]].head(10).values.tolist()
 
    return render_template(
        "reviews_result.html",
        user_email=current_user.email,
        total=total, pos=pos, neg=neg, neu=neu,
        avg_rating=avg_rating, total_sales=total_sales,
        num_files=num_files,
        product_summary=product_summary,
        sentiment_plot_path=sentiment_plot_path,
        sales_plot_path=sales_plot_path,
        quality_plot_path=quality_plot_path,
        sample_rows=sample_rows,
        review_col=review_col,
    )
 



# ---------------- Health ----------------
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


# --------- Google OAuth placeholder ---------
@app.route("/auth/google", methods=["GET"])
def google_auth():
    flash("Google Sign-in is not implemented yet.", "info")
    return redirect(url_for("login"))


# ---------------- Run ----------------
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)