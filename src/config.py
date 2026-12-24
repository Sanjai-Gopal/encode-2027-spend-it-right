from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
DELIVERABLES_DIR = ROOT_DIR / "deliverables"
WEB_DIR = ROOT_DIR / "web"

RAW_PARQUET = DATA_RAW_DIR / "shofo_tiktok.parquet"
POSTS_FEATURES_PATH = DATA_PROCESSED_DIR / "posts_features.parquet"
CREATORS_SUMMARY_PATH = DATA_PROCESSED_DIR / "creators_summary.parquet"
TOPIC_TIMESERIES_PATH = DATA_PROCESSED_DIR / "topic_timeseries.parquet"
EVAL_RESULTS_PATH = MODELS_DIR / "eval_results.json"

# Temporal split: treat 2025-07-01 as "today" for planning and evaluation
CUTOFF_DATE = "2025-07-01T00:00:00+00:00"

# Default example budget from problem statement (₹10,00,000 = 10 lakh INR)
DEFAULT_BUDGET_INR = 1_000_000

# Topic taxonomy keywords (matched against hashtags + description + transcript)
TOPIC_KEYWORDS = {
    "Beauty & Skincare": [
        "skincare", "sunscreen", "spf", "makeup", "beauty", "cosmetic", "glow",
        "serum", "moisturizer", "cleanser", "acne", "haircare", "lip", "grwm",
        "rosmar", "skin", "facial", "routine", "lotion", "cream",
    ],
    "Fitness & Sports": [
        "fitness", "gym", "workout", "nba", "basketball", "football", "soccer",
        "sports", "athlete", "training", "running", "yoga", "protein", "health",
        "lebron", "stephcurry", "espn", "bleacherreport", "match", "goal",
    ],
    "Food & Cooking": [
        "food", "recipe", "cooking", "tiktokfood", "chef", "asmr", "eat",
        "restaurant", "baking", "dessert", "coffee", "snack", "dinner", "kitchen",
        "taste", "yummy", "foodie", "drink", "meal",
    ],
    "Tech & Gaming": [
        "tech", "gaming", "game", "ai", "app", "phone", "laptop", "review",
        "unboxing", "software", "code", "setup", "minecraft", "fortnite",
        "playstation", "xbox", "gadget", "camera", "pc",
    ],
    "Fashion & Style": [
        "fashion", "outfit", "ootd", "style", "streetwear", "clothing", "shoes",
        "sneakers", "dress", "haul", "thrift", "lookbook", "wear", "accessories",
    ],
    "Education & Career": [
        "college", "student", "study", "learn", "tips", "howto", "tutorial",
        "career", "finance", "money", "business", "book", "science", "history",
        "explained", "university", "exam", "productivity",
    ],
    "Music & Dance": [
        "music", "dance", "song", "singer", "concert", "remix", "jerseyclub",
        "choreography", "dj", "guitar", "piano", "beat", "hiphop", "pop",
    ],
    "Travel & Vlog": [
        "travel", "vlog", "trip", "vacation", "hotel", "flight", "beach",
        "city", "explore", "adventure", "nature", "dayinmylife", "morning",
    ],
    "Pets & Animals": [
        "cat", "dog", "pet", "puppy", "kitten", "animal", "wildlife", "cute",
        "dogsoftiktok", "catsoftiktok", "bird",
    ],
    "Comedy & Entertainment": [
        "comedy", "funny", "meme", "skit", "prank", "reaction", "pov", "duet",
        "edit", "movie", "anime", "storytime", "relatable", "humor",
    ],
}

TOPICS = list(TOPIC_KEYWORDS.keys())
