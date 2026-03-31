# backend/seed_products.py
# ─────────────────────────────────────────────────────────────────────────────
# Run this ONCE to seed 200+ products across all 14 categories.
# Place this file in the same folder as app.py (backend/).
#
# Usage:
#   cd backend
#   python seed_products.py
#
# It is safe to run multiple times — it checks for existing products
# by name+category and skips duplicates.
# ─────────────────────────────────────────────────────────────────────────────

import os
import random
from datetime import datetime, timedelta
from pathlib import Path
from pymongo import MongoClient
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

client       = MongoClient(os.getenv("MONGODB_URI"))
db           = client[os.getenv("MONGODB_DBNAME", "sentiment_app")]
products_col = db["products"]

# ── Review templates per sentiment ──────────────────────────────────────────
POSITIVE_REVIEWS = [
    "Absolutely love this product. Works perfectly and exceeded all expectations.",
    "Fantastic build quality. Very happy with my purchase.",
    "Best product in its class. Highly recommend to everyone.",
    "Superb performance and great value for money.",
    "Arrived on time, packaging was perfect, product is excellent.",
    "Works exactly as described. Very satisfied with this purchase.",
    "Outstanding quality. I have bought multiple units for my family.",
    "Incredible product. Runs quietly and efficiently.",
    "Top notch quality and very easy to use. Would buy again.",
    "Excellent product. Does everything it promises and more.",
    "Really impressed with the build and finish quality.",
    "Perfect for daily use. No issues whatsoever after months of use.",
    "Great features at a very reasonable price. Very happy.",
    "Smooth performance and very reliable. Highly recommended.",
    "This is hands down the best purchase I have made this year.",
    "The quality is exceptional. Far better than competing brands.",
    "Very durable and well made. Definitely worth every penny.",
    "Setup was easy and performance is outstanding from day one.",
    "Brilliant product. My whole family is impressed.",
    "Delivery was fast, product is exactly as shown. Very pleased.",
]

NEUTRAL_REVIEWS = [
    "Decent product overall. Does what it says but nothing extraordinary.",
    "Average quality for the price. Gets the job done.",
    "It works fine. Nothing special but no major complaints either.",
    "Okay product. Some minor issues but generally acceptable.",
    "Neither great nor terrible. A fair product for the price.",
    "Works as expected. Packaging could be better though.",
    "Acceptable performance. Delivery took longer than expected.",
    "Not bad but not amazing either. Meets basic requirements.",
    "Product is functional. Instructions were a bit unclear.",
    "Reasonable quality. Could be improved in a few areas.",
    "It does the job. Would not call it exceptional but it works.",
    "Average experience. The product is fine for casual use.",
    "OK for the price. Do not expect premium quality at this range.",
    "Works adequately. Some features feel a bit basic.",
    "Satisfactory product. Not the best but not the worst.",
]

NEGATIVE_REVIEWS = [
    "Very disappointing. Stopped working after just a few weeks.",
    "Poor quality. Does not match the product description at all.",
    "Terrible experience. Would not recommend to anyone.",
    "Broke down within a month. Very poor durability.",
    "Customer support was unhelpful and the product is defective.",
    "Not worth the money. Much cheaper alternatives work better.",
    "Very loud and inefficient. Deeply disappointed.",
    "Product arrived damaged and support refused to replace it.",
    "Complete waste of money. Returned it immediately.",
    "Stopped functioning after minimal use. Very poor quality.",
    "Built cheaply, feels flimsy and unreliable.",
    "Overheats constantly. Safety concern with this product.",
    "Missing parts on arrival and no resolution from seller.",
    "Extremely dissatisfied. Would give zero stars if possible.",
    "Performance is far below what was advertised.",
]


def make_reviews(positive_pct: float, count: int = 10):
    """Generate a list of review dicts matching the desired positive percentage."""
    reviews = []
    pos_count = round(positive_pct / 100 * count)
    neu_count = round((100 - positive_pct) / 100 * count * 0.5)
    neg_count = count - pos_count - neu_count

    for _ in range(max(0, pos_count)):
        reviews.append({
            "text":      random.choice(POSITIVE_REVIEWS),
            "sentiment": "positive",
            "score":     round(random.uniform(0.75, 0.99), 3),
            "added_at":  datetime.utcnow() - timedelta(days=random.randint(1, 180)),
        })
    for _ in range(max(0, neu_count)):
        reviews.append({
            "text":      random.choice(NEUTRAL_REVIEWS),
            "sentiment": "neutral",
            "score":     round(random.uniform(0.45, 0.65), 3),
            "added_at":  datetime.utcnow() - timedelta(days=random.randint(1, 180)),
        })
    for _ in range(max(0, neg_count)):
        reviews.append({
            "text":      random.choice(NEGATIVE_REVIEWS),
            "sentiment": "negative",
            "score":     round(random.uniform(0.60, 0.90), 3),
            "added_at":  datetime.utcnow() - timedelta(days=random.randint(1, 180)),
        })

    random.shuffle(reviews)
    return reviews


def make_product(name, brand, category, positive_pct, trend=0, review_count=10):
    reviews = make_reviews(positive_pct, review_count)
    actual_pos = sum(1 for r in reviews if r["sentiment"] == "positive")
    actual_pct = round(actual_pos / len(reviews) * 100, 1) if reviews else 0.0
    avg_score  = round(sum(r["score"] for r in reviews) / len(reviews) * 100, 1) if reviews else 0.0
    overall    = (
        "positive" if actual_pct >= 60 else
        "negative" if actual_pct <= 30 else
        "neutral"
    )
    return {
        "name":              name,
        "brand":             brand,
        "category":          category,
        "reviews":           reviews,
        "review_count":      len(reviews),
        "positive_pct":      actual_pct,
        "avg_score":         avg_score,
        "overall_sentiment": overall,
        "trend":             trend,
        "created_at":        datetime.utcnow(),
    }


# ── Product catalogue ────────────────────────────────────────────────────────
# Format: (name, brand, category, positive_pct, trend)
# positive_pct controls ranking — higher = appears first in the table.

PRODUCTS = [

    # ── MOBILE (20 products) ──────────────────────────────────────────────────
    ("iPhone 15 Pro Max",        "Apple",     "mobile",  97, 5),
    ("iPhone 15 Pro",            "Apple",     "mobile",  95, 4),
    ("iPhone 15",                "Apple",     "mobile",  90, 3),
    ("iPhone 14 Pro",            "Apple",     "mobile",  88, 2),
    ("Samsung Galaxy S24 Ultra", "Samsung",   "mobile",  92, 4),
    ("Samsung Galaxy S24+",      "Samsung",   "mobile",  88, 3),
    ("Samsung Galaxy S24",       "Samsung",   "mobile",  84, 2),
    ("Samsung Galaxy A55",       "Samsung",   "mobile",  76, 1),
    ("Google Pixel 9 Pro",       "Google",    "mobile",  91, 4),
    ("Google Pixel 9",           "Google",    "mobile",  87, 3),
    ("Google Pixel 8a",          "Google",    "mobile",  80, 1),
    ("OnePlus 12",               "OnePlus",   "mobile",  85, 2),
    ("OnePlus 12R",              "OnePlus",   "mobile",  78, 1),
    ("Xiaomi 14 Ultra",          "Xiaomi",    "mobile",  83, 2),
    ("Xiaomi 14",                "Xiaomi",    "mobile",  79, 1),
    ("Realme GT 6",              "Realme",    "mobile",  72, 0),
    ("Vivo X100 Pro",            "Vivo",      "mobile",  81, 2),
    ("Oppo Find X7",             "Oppo",      "mobile",  75, 0),
    ("Nothing Phone 2a",         "Nothing",   "mobile",  70, -1),
    ("Motorola Edge 50 Pro",     "Motorola",  "mobile",  66, -2),

    # ── LAPTOP (20 products) ──────────────────────────────────────────────────
    ("MacBook Pro 16 M3 Max",    "Apple",   "laptop",  98, 6),
    ("MacBook Pro 14 M3 Pro",    "Apple",   "laptop",  96, 5),
    ("MacBook Air M3",           "Apple",   "laptop",  94, 4),
    ("MacBook Air M2",           "Apple",   "laptop",  91, 3),
    ("Dell XPS 15 9530",         "Dell",    "laptop",  87, 3),
    ("Dell XPS 13 Plus",         "Dell",    "laptop",  83, 2),
    ("Dell Inspiron 15 3000",    "Dell",    "laptop",  62, -1),
    ("Lenovo ThinkPad X1 Carbon","Lenovo",  "laptop",  93, 4),
    ("Lenovo IdeaPad Slim 5",    "Lenovo",  "laptop",  74, 0),
    ("Lenovo Legion Pro 7",      "Lenovo",  "laptop",  86, 2),
    ("ASUS ROG Zephyrus G16",    "ASUS",    "laptop",  88, 3),
    ("ASUS VivoBook S15",        "ASUS",    "laptop",  71, 0),
    ("ASUS ZenBook 14",          "ASUS",    "laptop",  78, 1),
    ("HP Spectre x360 14",       "HP",      "laptop",  85, 2),
    ("HP Envy 15",               "HP",      "laptop",  69, -1),
    ("HP Pavilion 15",           "HP",      "laptop",  58, -2),
    ("Microsoft Surface Pro 9",  "Microsoft","laptop", 80, 1),
    ("Acer Swift Go 14",         "Acer",    "laptop",  73, 0),
    ("Acer Predator Helios 16",  "Acer",    "laptop",  82, 2),
    ("MSI Titan GT77",           "MSI",     "laptop",  77, 1),

    # ── HEADSET (20 products) ─────────────────────────────────────────────────
    ("Sony WH-1000XM5",          "Sony",      "headset", 97, 5),
    ("Sony WH-1000XM4",          "Sony",      "headset", 93, 3),
    ("Sony WF-1000XM5",          "Sony",      "headset", 91, 3),
    ("Apple AirPods Pro 2",      "Apple",     "headset", 92, 4),
    ("Apple AirPods 4",          "Apple",     "headset", 88, 3),
    ("Apple AirPods Max",        "Apple",     "headset", 85, 2),
    ("Bose QuietComfort 45",     "Bose",      "headset", 90, 3),
    ("Bose QuietComfort Ultra",  "Bose",      "headset", 94, 4),
    ("Bose SoundSport Free",     "Bose",      "headset", 72, 0),
    ("Samsung Galaxy Buds 3 Pro","Samsung",   "headset", 84, 2),
    ("Samsung Galaxy Buds 3",    "Samsung",   "headset", 78, 1),
    ("Jabra Evolve2 85",         "Jabra",     "headset", 87, 2),
    ("Jabra Elite 10",           "Jabra",     "headset", 83, 2),
    ("Sennheiser Momentum 4",    "Sennheiser","headset", 89, 3),
    ("Sennheiser HD 660S2",      "Sennheiser","headset", 86, 2),
    ("JBL Tour One M2",          "JBL",       "headset", 76, 0),
    ("JBL Live 770NC",           "JBL",       "headset", 70, -1),
    ("Anker Soundcore Q45",      "Anker",     "headset", 65, -1),
    ("Skullcandy Crusher ANC 2", "Skullcandy","headset", 60, -2),
    ("Beats Studio Pro",         "Beats",     "headset", 73, 0),

    # ── TABLET (15 products) ──────────────────────────────────────────────────
    ("iPad Pro 13 M4",           "Apple",     "tablet",  97, 5),
    ("iPad Pro 11 M4",           "Apple",     "tablet",  95, 4),
    ("iPad Air M2",              "Apple",     "tablet",  92, 3),
    ("iPad mini 7",              "Apple",     "tablet",  88, 3),
    ("iPad 10th Gen",            "Apple",     "tablet",  82, 1),
    ("Samsung Galaxy Tab S9 Ultra","Samsung", "tablet",  90, 3),
    ("Samsung Galaxy Tab S9+",   "Samsung",   "tablet",  87, 2),
    ("Samsung Galaxy Tab S9",    "Samsung",   "tablet",  83, 2),
    ("Samsung Galaxy Tab A9+",   "Samsung",   "tablet",  70, 0),
    ("Microsoft Surface Pro 10", "Microsoft", "tablet",  84, 2),
    ("Lenovo Tab P12 Pro",       "Lenovo",    "tablet",  76, 0),
    ("Xiaomi Pad 6 Pro",         "Xiaomi",    "tablet",  78, 1),
    ("Realme Pad X",             "Realme",    "tablet",  62, -1),
    ("Amazon Fire HD 10 Plus",   "Amazon",    "tablet",  65, -1),
    ("Huawei MatePad Pro 13.2",  "Huawei",    "tablet",  80, 1),

    # ── SMARTWATCH (15 products) ──────────────────────────────────────────────
    ("Apple Watch Ultra 2",      "Apple",     "smartwatch", 96, 5),
    ("Apple Watch Series 10",    "Apple",     "smartwatch", 93, 4),
    ("Apple Watch SE 2",         "Apple",     "smartwatch", 86, 2),
    ("Samsung Galaxy Watch 7",   "Samsung",   "smartwatch", 88, 3),
    ("Samsung Galaxy Watch Ultra","Samsung",  "smartwatch", 91, 4),
    ("Garmin Fenix 8",           "Garmin",    "smartwatch", 94, 4),
    ("Garmin Forerunner 965",    "Garmin",    "smartwatch", 90, 3),
    ("Garmin Venu 3",            "Garmin",    "smartwatch", 85, 2),
    ("Fitbit Sense 2",           "Fitbit",    "smartwatch", 74, 0),
    ("Fitbit Charge 6",          "Fitbit",    "smartwatch", 71, 0),
    ("Google Pixel Watch 3",     "Google",    "smartwatch", 82, 1),
    ("Huawei Watch GT 4",        "Huawei",    "smartwatch", 79, 1),
    ("Amazfit GTR 4",            "Amazfit",   "smartwatch", 72, 0),
    ("Noise ColorFit Pro 4",     "Noise",     "smartwatch", 60, -2),
    ("boAt Xtend Pro",           "boAt",      "smartwatch", 57, -2),

    # ── TV (15 products) ──────────────────────────────────────────────────────
    ("LG C4 OLED 65",            "LG",        "tv",  98, 6),
    ("LG C4 OLED 55",            "LG",        "tv",  96, 5),
    ("LG G4 OLED 65",            "LG",        "tv",  97, 5),
    ("Samsung QN90D Neo QLED",   "Samsung",   "tv",  90, 3),
    ("Samsung S95D OLED",        "Samsung",   "tv",  93, 4),
    ("Samsung QE55Q80D",         "Samsung",   "tv",  82, 1),
    ("Sony Bravia XR A95L",      "Sony",      "tv",  95, 4),
    ("Sony Bravia XR A80L",      "Sony",      "tv",  88, 3),
    ("Sony X90L 4K",             "Sony",      "tv",  80, 1),
    ("TCL C845 QLED",            "TCL",       "tv",  76, 0),
    ("TCL 50P635",               "TCL",       "tv",  63, -1),
    ("Hisense U8K Mini-LED",     "Hisense",   "tv",  78, 1),
    ("Hisense A6H 43",           "Hisense",   "tv",  61, -1),
    ("Panasonic Z95A OLED",      "Panasonic", "tv",  85, 2),
    ("Mi TV 5X 55",              "Xiaomi",    "tv",  67, -1),

    # ── CAMERA (15 products) ──────────────────────────────────────────────────
    ("Sony A7R V",               "Sony",      "camera",  96, 5),
    ("Sony A7 IV",               "Sony",      "camera",  94, 4),
    ("Sony ZV-E10 II",           "Sony",      "camera",  82, 1),
    ("Canon EOS R5 Mark II",     "Canon",     "camera",  95, 4),
    ("Canon EOS R6 Mark II",     "Canon",     "camera",  91, 3),
    ("Canon EOS M50 Mark II",    "Canon",     "camera",  74, 0),
    ("Nikon Z8",                 "Nikon",     "camera",  93, 3),
    ("Nikon Z6 III",             "Nikon",     "camera",  89, 3),
    ("Nikon Z30",                "Nikon",     "camera",  77, 0),
    ("Fujifilm X-T5",            "Fujifilm",  "camera",  90, 3),
    ("Fujifilm X100VI",          "Fujifilm",  "camera",  92, 4),
    ("Fujifilm GFX100S II",      "Fujifilm",  "camera",  88, 3),
    ("Panasonic S5 II",          "Panasonic", "camera",  85, 2),
    ("OM System OM-5",           "OM System", "camera",  79, 1),
    ("GoPro Hero 13 Black",      "GoPro",     "camera",  83, 2),

    # ── MONITOR (15 products) ─────────────────────────────────────────────────
    ("LG 27GP950-B UltraGear",   "LG",         "monitor", 93, 4),
    ("LG 32UN880-B Ergo",        "LG",         "monitor", 88, 2),
    ("LG 27UK850-W 4K",          "LG",         "monitor", 80, 1),
    ("Samsung Odyssey G9",       "Samsung",    "monitor", 91, 3),
    ("Samsung Smart Monitor M8", "Samsung",    "monitor", 85, 2),
    ("Samsung ViewFinity S9",    "Samsung",    "monitor", 87, 2),
    ("Dell UltraSharp U2723DE",  "Dell",       "monitor", 94, 4),
    ("Dell S2722QC 4K",          "Dell",       "monitor", 82, 1),
    ("ASUS ProArt PA32UCX",      "ASUS",       "monitor", 92, 3),
    ("ASUS ROG Swift PG32UQX",   "ASUS",       "monitor", 89, 3),
    ("BenQ EW3280U",             "BenQ",       "monitor", 83, 2),
    ("Acer Predator XB283K",     "Acer",       "monitor", 79, 1),
    ("AOC Q27G3XMN",             "AOC",        "monitor", 72, 0),
    ("MSI MAG274QRF-QD",         "MSI",        "monitor", 76, 0),
    ("Philips 279M1RV",          "Philips",    "monitor", 78, 1),

    # ── FRIDGE (15 products) ──────────────────────────────────────────────────
    ("Samsung Family Hub 36",    "Samsung",    "fridge",  92, 4),
    ("Samsung Bespoke 4-Door",   "Samsung",    "fridge",  88, 3),
    ("Samsung RT42CG6886S9",     "Samsung",    "fridge",  78, 1),
    ("LG InstaView 27 cu ft",    "LG",         "fridge",  90, 3),
    ("LG GN-H702HLHU",           "LG",         "fridge",  85, 2),
    ("LG GL-B201ABSY",           "LG",         "fridge",  70, 0),
    ("Whirlpool WRS325SDHZ",     "Whirlpool",  "fridge",  74, 0),
    ("Whirlpool WRF535SWHZ",     "Whirlpool",  "fridge",  71, -1),
    ("GE Profile PYE22KYNFS",    "GE",         "fridge",  82, 1),
    ("GE GTS22KGNRBB",           "GE",         "fridge",  65, -1),
    ("Bosch B36CT81ENS",         "Bosch",      "fridge",  86, 2),
    ("Liebherr CBNbsd 576i",     "Liebherr",   "fridge",  89, 3),
    ("Haier HRF-622ISB6",        "Haier",      "fridge",  68, -1),
    ("Godrej RT EON Valor",      "Godrej",     "fridge",  72, 0),
    ("Voltas Beko RFF295D",      "Voltas",     "fridge",  66, -1),

    # ── WASHING MACHINE (15 products) ────────────────────────────────────────
    ("LG F4V912BTSE TurboWash",  "LG",         "washing_machine", 94, 5),
    ("LG F6V1010BTSE",           "LG",         "washing_machine", 90, 3),
    ("LG FHM1408BDL",            "LG",         "washing_machine", 76, 0),
    ("Samsung WW12DG8B6DABLE",   "Samsung",    "washing_machine", 91, 3),
    ("Samsung WF46BG6500W",      "Samsung",    "washing_machine", 86, 2),
    ("Samsung WA65A4002VS",      "Samsung",    "washing_machine", 71, 0),
    ("Bosch Serie 8 WAX32EH0GB", "Bosch",      "washing_machine", 93, 4),
    ("Bosch Serie 6 WGG142Z0GB", "Bosch",      "washing_machine", 85, 2),
    ("Whirlpool W8 WWD 14AI",    "Whirlpool",  "washing_machine", 80, 1),
    ("IFB Senator WXS",          "IFB",        "washing_machine", 83, 2),
    ("IFB TL-SDSS 8.0",          "IFB",        "washing_machine", 74, 0),
    ("Haier HW80-B14979S",       "Haier",      "washing_machine", 68, -1),
    ("Godrej WTA EON Allure",    "Godrej",     "washing_machine", 65, -2),
    ("Midea MF100W60-1",         "Midea",      "washing_machine", 70, 0),
    ("Panasonic NA-147MB3L",     "Panasonic",  "washing_machine", 72, 0),

    # ── AIR CONDITIONER (15 products) ────────────────────────────────────────
    ("Daikin FTKF50UV 1.5T",     "Daikin",     "air_conditioner", 95, 5),
    ("Daikin JTKJ50TV 1.5T",     "Daikin",     "air_conditioner", 92, 4),
    ("Daikin ATL35TV 1T",        "Daikin",     "air_conditioner", 85, 2),
    ("LG PS-Q19YNZE 1.5T",       "LG",         "air_conditioner", 90, 3),
    ("LG LS-Q18MWZA 1.5T",       "LG",         "air_conditioner", 86, 2),
    ("LG LW8017ERSM",            "LG",         "air_conditioner", 74, 0),
    ("Voltas 185V DZW 1.5T",     "Voltas",     "air_conditioner", 83, 1),
    ("Voltas 123V CZT 1T",       "Voltas",     "air_conditioner", 76, 0),
    ("Samsung AR18CY3ARWK 1.5T", "Samsung",    "air_conditioner", 88, 2),
    ("Samsung WindFree 1T",      "Samsung",    "air_conditioner", 84, 2),
    ("Carrier 18K 5-Star",       "Carrier",    "air_conditioner", 80, 1),
    ("Hitachi RAS.F518HCEA",     "Hitachi",    "air_conditioner", 78, 1),
    ("Blue Star IC318YATU",      "Blue Star",  "air_conditioner", 68, -1),
    ("Godrej GIC 18HTC5-WTA",    "Godrej",     "air_conditioner", 62, -2),
    ("Whirlpool 1.5T Magicool",  "Whirlpool",  "air_conditioner", 71, 0),

    # ── MICROWAVE (15 products) ───────────────────────────────────────────────
    ("Panasonic NN-SN966S",      "Panasonic",  "microwave", 91, 4),
    ("Panasonic NN-CD87KS",      "Panasonic",  "microwave", 87, 3),
    ("LG MH6565DIS",             "LG",         "microwave", 88, 3),
    ("LG MC2146BRT",             "LG",         "microwave", 82, 1),
    ("Samsung MC28H5025VK",      "Samsung",    "microwave", 85, 2),
    ("Samsung MS28J5255QS",      "Samsung",    "microwave", 76, 0),
    ("IFB 30 L Convection",      "IFB",        "microwave", 84, 2),
    ("IFB 25 L Solo",            "IFB",        "microwave", 74, 0),
    ("Morphy Richards MWO 20MS", "Morphy",     "microwave", 78, 1),
    ("Toshiba EM925A5A-SS",      "Toshiba",    "microwave", 80, 1),
    ("Bosch HMT75G651B",         "Bosch",      "microwave", 86, 2),
    ("Sharp R-372KM",            "Sharp",      "microwave", 71, 0),
    ("Godrej GME 725 CF1 PZ",    "Godrej",     "microwave", 66, -1),
    ("Whirlpool Magicook Pro 20", "Whirlpool", "microwave", 69, -1),
    ("Haier HIL2801RBSF",        "Haier",      "microwave", 63, -2),

    # ── AIR FRYER (15 products) ───────────────────────────────────────────────
    ("Philips Premium XXL HD9861","Philips",   "air_fryer", 95, 5),
    ("Philips Essential XL HD9270","Philips",  "air_fryer", 90, 3),
    ("Philips Compact HD9200",   "Philips",    "air_fryer", 84, 2),
    ("Ninja AF161 Max XL",       "Ninja",      "air_fryer", 93, 4),
    ("Ninja Foodi 2-Basket",     "Ninja",      "air_fryer", 91, 3),
    ("COSORI CAF-L501-KEUR",     "COSORI",     "air_fryer", 88, 3),
    ("COSORI Dual Blaze 6.8L",   "COSORI",     "air_fryer", 85, 2),
    ("Instant Vortex Plus 6QT",  "Instant",    "air_fryer", 87, 2),
    ("Instant Vortex 4-in-1",    "Instant",    "air_fryer", 80, 1),
    ("Tefal Easy Fry XXL EY801D","Tefal",      "air_fryer", 83, 2),
    ("Tefal ActiFry Genius",     "Tefal",      "air_fryer", 78, 1),
    ("Mi Smart Air Fryer 3.5L",  "Xiaomi",     "air_fryer", 72, 0),
    ("Pigeon Healthifry 4L",     "Pigeon",     "air_fryer", 65, -1),
    ("Borosil Prima 14L OTG",    "Borosil",    "air_fryer", 68, -1),
    ("Glen GL 5018",             "Glen",       "air_fryer", 60, -2),

    # ── BREAD TOASTER (15 products) ───────────────────────────────────────────
    ("Breville BTA840XL Die-Cast","Breville",  "bread_toaster", 95, 5),
    ("Breville BTA720XL Lift",   "Breville",   "bread_toaster", 92, 4),
    ("Cuisinart CPT-435 4-Slot", "Cuisinart",  "bread_toaster", 90, 3),
    ("Cuisinart CPT-180 Metal",  "Cuisinart",  "bread_toaster", 85, 2),
    ("Dualit NewGen 4-Slot",     "Dualit",     "bread_toaster", 88, 3),
    ("KitchenAid KMT4115CU",     "KitchenAid","bread_toaster", 87, 2),
    ("Morphy Richards 220024",   "Morphy",     "bread_toaster", 82, 1),
    ("Morphy Richards Equip",    "Morphy",     "bread_toaster", 76, 0),
    ("Philips HD2590 2-Slice",   "Philips",    "bread_toaster", 80, 1),
    ("Tefal TT760140 4-Slice",   "Tefal",      "bread_toaster", 78, 1),
    ("Russell Hobbs 23620",      "Russell",    "bread_toaster", 74, 0),
    ("Bajaj ATX 9 750W",         "Bajaj",      "bread_toaster", 68, -1),
    ("Prestige PPTPKB",          "Prestige",   "bread_toaster", 65, -1),
    ("Havells Crust",            "Havells",    "bread_toaster", 62, -2),
    ("Usha PT 3720",             "Usha",       "bread_toaster", 58, -2),
]


# ── Seed function ─────────────────────────────────────────────────────────────
def seed():
    inserted = 0
    skipped  = 0
    errors   = 0

    for entry in PRODUCTS:
        name, brand, category, positive_pct, trend = entry

        # Skip if already exists (idempotent)
        exists = products_col.find_one({"name": name, "category": category})
        if exists:
            skipped += 1
            continue

        try:
            doc = make_product(
                name=name,
                brand=brand,
                category=category,
                positive_pct=positive_pct,
                trend=trend,
                review_count=random.randint(8, 15),  # 8–15 reviews per product
            )
            products_col.insert_one(doc)
            inserted += 1
            print(f"  ✅  {category:<18} {name}")
        except Exception as e:
            errors += 1
            print(f"  ❌  {name}: {e}")

    print()
    print("─" * 50)
    print(f"  Inserted : {inserted}")
    print(f"  Skipped  : {skipped}  (already existed)")
    print(f"  Errors   : {errors}")
    print("─" * 50)
    total = products_col.count_documents({})
    print(f"  Total products in DB: {total}")


if __name__ == "__main__":
    print("Seeding products...\n")
    seed()
    print("\nDone. Refresh your Flask app to see the changes.")