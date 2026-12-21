"""Paths and tunable parameters, kept in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DEVICES_CSV = DATA / "kotoporbe_models_2026-12-02.csv"
RAW_CSV = DATA / "flipkart_com-ecommerce_sample.csv"
CLEAN_JSON = DATA / "products_clean.json"
INDEX_JSON = DATA / "index.json"
QUERIES_JSON = DATA / "eval_queries.json"
RESULTS_JSON = DATA / "eval_results.json"
TUNING_JSON = DATA / "tuning_results.json"

# The two sources use different currencies, so every price is stored in US
# dollars at these fixed rates. The original price is kept next to it.
INR_PER_USD = 92.67      # open.er-api.com, 20 December 2026
BDT_PER_USD = 124.61     # same source and day

# BM25 parameters: best NDCG@10 on the tuning queries (see src/evaluate.py).
K1 = 1.2
B = 0.9
# Score multiplier for products whose category is named in the query.
CATEGORY_BOOST = 2.0

# A term in the title is stronger evidence than the same term in a long
# description, so term frequencies are weighted by field before indexing.
FIELD_WEIGHTS = {
    "title": 3,
    "brand": 2,
    "category": 2,
    "specifications": 1,
    "description": 1,
}

TOP_K = 5
