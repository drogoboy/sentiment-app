# backend/categories_routes.py
# ─────────────────────────────────────────────────────────────────────────────
# Register in app.py:
#   from categories_routes import categories_bp, attach_review_to_product
#   app.register_blueprint(categories_bp)
# ─────────────────────────────────────────────────────────────────────────────

import os
from datetime import datetime
from pathlib import Path

from flask import Blueprint, render_template, redirect, url_for, flash, request, jsonify
from flask_login import login_required, current_user
from pymongo import MongoClient
from bson.objectid import ObjectId
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

_mongo_client = MongoClient(os.getenv("MONGODB_URI"))
_db           = _mongo_client[os.getenv("MONGODB_DBNAME", "sentiment_app")]
products_col  = _db["products"]

try:
    products_col.create_index([("category", 1), ("positive_pct", -1)])
    products_col.create_index([("category", 1)])
except Exception:
    pass

categories_bp = Blueprint("categories", __name__)


# ── Category metadata ────────────────────────────────────────────────────────
# Each category belongs to a group for the overview page grouping.
CATEGORY_META = {
    # ── Electronics ──
    "mobile":      {"name": "Mobile",       "icon": "📱", "group": "Electronics",       "description": "Smartphones and mobile devices"},
    "laptop":      {"name": "Laptop",       "icon": "💻", "group": "Electronics",       "description": "Laptops, notebooks and ultrabooks"},
    "headset":     {"name": "Headset",      "icon": "🎧", "group": "Electronics",       "description": "Headphones, earbuds and audio gear"},
    "tablet":      {"name": "Tablet",       "icon": "📟", "group": "Electronics",       "description": "Tablets and e-readers"},
    "smartwatch":  {"name": "Smartwatch",   "icon": "⌚", "group": "Electronics",       "description": "Smartwatches and fitness trackers"},
    "tv":          {"name": "TV",           "icon": "📺", "group": "Electronics",       "description": "Televisions and displays"},
    "camera":      {"name": "Camera",       "icon": "📷", "group": "Electronics",       "description": "Cameras and photography accessories"},
    "monitor":     {"name": "Monitor",      "icon": "🖥️", "group": "Electronics",       "description": "Computer monitors and displays"},
    # ── Home Appliances ──
    "fridge":      {"name": "Fridge",       "icon": "🧊", "group": "Home Appliances",   "description": "Refrigerators and freezers"},
    "washing_machine": {"name": "Washing Machine", "icon": "🫧", "group": "Home Appliances", "description": "Washing machines and dryers"},
    "air_conditioner": {"name": "Air Conditioner", "icon": "❄️", "group": "Home Appliances", "description": "Air conditioners and cooling units"},
    "microwave":   {"name": "Microwave",    "icon": "📡", "group": "Home Appliances",   "description": "Microwave ovens and convection ovens"},
    "air_fryer":   {"name": "Air Fryer",    "icon": "🍟", "group": "Home Appliances",   "description": "Air fryers and compact ovens"},
    "bread_toaster": {"name": "Bread Toaster", "icon": "🍞", "group": "Home Appliances", "description": "Toasters and toaster ovens"},
}

# Group display order
GROUP_ORDER = ["Electronics", "Home Appliances"]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def recompute_product(product_id: str):
    """Recalculate aggregates for a product after reviews change."""
    try:
        pid = ObjectId(product_id)
    except Exception:
        return

    doc = products_col.find_one({"_id": pid}, {"reviews": 1})
    if not doc:
        return

    reviews = doc.get("reviews", [])
    total   = len(reviews)
    if total == 0:
        return

    pos_count = sum(1 for r in reviews if r.get("sentiment") == "positive")
    pos_pct   = round(pos_count / total * 100, 1)
    avg_score = round(sum(r.get("score", 0.0) for r in reviews) / total * 100, 1)
    overall   = (
        "positive" if pos_pct >= 60 else
        "negative" if pos_pct <= 30 else
        "neutral"
    )

    products_col.update_one(
        {"_id": pid},
        {"$set": {
            "review_count":      total,
            "positive_pct":      pos_pct,
            "avg_score":         avg_score,
            "overall_sentiment": overall,
        }}
    )


def attach_review_to_product(product_id: str, text: str, sentiment: str, score: float):
    """
    Append a review to a product and recompute aggregates.

    Call from /predict when request body includes product_id:

        from categories_routes import attach_review_to_product

        if data.get("product_id"):
            attach_review_to_product(
                product_id = data["product_id"],
                text       = cleaned,
                sentiment  = res["label"],
                score      = res["score"]
            )
    """
    try:
        pid = ObjectId(product_id)
    except Exception:
        return

    products_col.update_one(
        {"_id": pid},
        {"$push": {"reviews": {
            "text":      text,
            "sentiment": sentiment,
            "score":     score,
            "added_at":  datetime.utcnow(),
        }}}
    )
    recompute_product(product_id)


def _get_category_data(slug: str) -> dict:
    """
    Fetch all products for a category slug sorted by positive_pct descending.
    """
    raw_docs = list(
        products_col.find(
            {"category": slug},
            {
                "name": 1, "brand": 1,
                "positive_pct": 1, "avg_score": 1,
                "overall_sentiment": 1, "review_count": 1, "trend": 1,
            }
        ).sort("positive_pct", -1)  # highest positive % first
    )

    products = []
    for d in raw_docs:
        products.append({
            "_id":               str(d["_id"]),
            "name":              d.get("name",              "Unnamed Product"),
            "brand":             d.get("brand",             "—"),
            "positive_pct":      d.get("positive_pct",      0.0),
            "avg_score":         d.get("avg_score",         0.0),
            "overall_sentiment": d.get("overall_sentiment", "neutral"),
            "review_count":      d.get("review_count",      0),
            "trend":             d.get("trend",             0),
        })

    total_reviews = sum(p["review_count"] for p in products)
    top_product   = products[0]["name"] if products else None
    meta          = CATEGORY_META[slug]

    return {
        "slug":          slug,
        "name":          meta["name"],
        "icon":          meta["icon"],
        "group":         meta["group"],
        "description":   meta["description"],
        "product_count": len(products),
        "review_count":  total_reviews,
        "top_product":   top_product,
        "products":      products,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Route: /categories  — grouped overview of all categories
# ─────────────────────────────────────────────────────────────────────────────
@categories_bp.route("/categories", methods=["GET"])
@login_required
def categories_page():
    all_cats       = []
    total_products = 0
    total_reviews  = 0

    for slug in CATEGORY_META:
        cat_data = _get_category_data(slug)
        all_cats.append(cat_data)
        total_products += cat_data["product_count"]
        total_reviews  += cat_data["review_count"]

    # Build grouped structure for the template
    groups = {}
    for group_name in GROUP_ORDER:
        groups[group_name] = [c for c in all_cats if c["group"] == group_name]

    return render_template(
        "categories.html",
        groups=groups,
        group_order=GROUP_ORDER,
        all_cats=all_cats,
        total_products=total_products,
        total_reviews=total_reviews,
        total_categories=len(CATEGORY_META),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Route: /categories/<slug>  — single category products table (desc order)
# ─────────────────────────────────────────────────────────────────────────────
@categories_bp.route("/categories/<slug>", methods=["GET"])
@login_required
def category_detail(slug: str):
    if slug not in CATEGORY_META:
        flash(f"Category '{slug}' does not exist.", "error")
        return redirect(url_for("categories.categories_page"))

    cat_data = _get_category_data(slug)

    return render_template(
        "category_detail.html",
        category={
            "slug":        slug,
            "name":        cat_data["name"],
            "icon":        cat_data["icon"],
            "group":       cat_data["group"],
            "description": cat_data["description"],
        },
        products=cat_data["products"],   # already sorted positive_pct DESC
        total_reviews=cat_data["review_count"],
    )


# ─────────────────────────────────────────────────────────────────────────────
# API: POST /api/products  — add a product manually
# ─────────────────────────────────────────────────────────────────────────────
@categories_bp.route("/api/products", methods=["POST"])
@login_required
def add_product():
    """
    Body (JSON):
    {
        "name":     "Samsung RF28",
        "brand":    "Samsung",
        "category": "fridge"
    }
    """
    data     = request.get_json(silent=True) or {}
    name     = (data.get("name")     or "").strip()
    brand    = (data.get("brand")    or "").strip()
    category = (data.get("category") or "").strip().lower()

    if not name:
        return jsonify({"error": "'name' is required."}), 400
    if not brand:
        return jsonify({"error": "'brand' is required."}), 400
    if category not in CATEGORY_META:
        return jsonify({
            "error": f"'category' must be one of: {sorted(CATEGORY_META.keys())}"
        }), 400

    doc = {
        "name":              name,
        "brand":             brand,
        "category":          category,
        "reviews":           [],
        "review_count":      0,
        "positive_pct":      0.0,
        "avg_score":         0.0,
        "overall_sentiment": "neutral",
        "trend":             0,
        "created_at":        datetime.utcnow(),
    }

    result = products_col.insert_one(doc)
    return jsonify({
        "inserted_id": str(result.inserted_id),
        "message":     "Product added successfully."
    }), 201


# ─────────────────────────────────────────────────────────────────────────────
# API: GET /api/products/<product_id>
# ─────────────────────────────────────────────────────────────────────────────
@categories_bp.route("/api/products/<product_id>", methods=["GET"])
@login_required
def get_product(product_id: str):
    try:
        pid = ObjectId(product_id)
    except Exception:
        return jsonify({"error": "Invalid product_id."}), 400

    doc = products_col.find_one({"_id": pid})
    if not doc:
        return jsonify({"error": "Product not found."}), 404

    doc["_id"] = str(doc["_id"])
    if "created_at" in doc:
        doc["created_at"] = doc["created_at"].isoformat()
    for r in doc.get("reviews", []):
        if "added_at" in r:
            r["added_at"] = r["added_at"].isoformat()

    return jsonify(doc), 200


# ─────────────────────────────────────────────────────────────────────────────
# API: DELETE /api/products/<product_id>
# ─────────────────────────────────────────────────────────────────────────────
@categories_bp.route("/api/products/<product_id>", methods=["DELETE"])
@login_required
def delete_product(product_id: str):
    try:
        pid = ObjectId(product_id)
    except Exception:
        return jsonify({"error": "Invalid product_id."}), 400

    result = products_col.delete_one({"_id": pid})
    if result.deleted_count == 0:
        return jsonify({"error": "Product not found."}), 404

    return jsonify({"message": "Product deleted."}), 200


# ─────────────────────────────────────────────────────────────────────────────
# MONGODB DOCUMENT SCHEMA
# ─────────────────────────────────────────────────────────────────────────────
# Valid category slugs:
#   Electronics   → mobile | laptop | headset | tablet | smartwatch | tv | camera | monitor
#   Home Appliances → fridge | washing_machine | air_conditioner | microwave | air_fryer | bread_toaster
#
# Minimal insert (no reviews yet):
#   db.products.insertOne({ "name": "LG InstaView", "brand": "LG", "category": "fridge" })
#
# Full insert with aggregates pre-filled (for immediate ranking):
#   db.products.insertOne({
#     "name":               "Samsung Family Hub",
#     "brand":              "Samsung",
#     "category":           "fridge",
#     "reviews":            [],
#     "review_count":       0,
#     "positive_pct":       85.0,      ← controls ranking position
#     "avg_score":          88.0,
#     "overall_sentiment":  "positive",
#     "trend":              3          ← positive = trending up, negative = down, 0 = flat
#   })
# ─────────────────────────────────────────────────────────────────────────────