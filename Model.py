""" 
Model module for the Flask app.
 - Precomputed artifacts present in same folder:
    * tfidf.pkl           (TfidfVectorizer)
    * XGBoost.pkl         (trained classifier)
    * user_sim.pkl        (user-user cosine similarity DataFrame)
    * item_sim.pkl        (item-item cosine similarity DataFrame)
    * train_matrix.pkl    (DataFrame of user x item ratings used for recommendation)
"""

import os
import pickle
import re
from typing import List

import numpy as np
import pandas as pd

# Import sklearn need at runtime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------- config ----------
ARTIFACTS = [
    "tfidf.pkl",
    "XGBoost.pkl",       
    "user_sim.pkl",
    "item_sim.pkl",
    "train_matrix.pkl",
]

# ---------- load pickle file ----------
def _load_pickle(name: str):
    if not os.path.exists(name):
        raise FileNotFoundError(f"Required artifact not found: {name}")
    with open(name, "rb") as f:
        return pickle.load(f)

def _find_model_file():
    # prefer XGBoost.pkl, then best_model.pkl, then any *.pkl matching common names
    candidates = ["XGBoost.pkl", "LogisticRegression.pkl", "RandomForest.pkl", "NaiveBayes.pkl"]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None

# ---------- text cleaning 
STOP = set()  

def clean_text_simple(t):
    """ cleaning: lowercase, strip URLs and non-alpha, collapse spaces."""
    if t is None:
        return ""
    s = str(t).lower()
    s = re.sub(r"http\S+|www\S+", " ", s)
    s = re.sub(r"[^a-z\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# ---------- load artifacts ----------
try:
    tfidf = _load_pickle("tfidf.pkl")
    # ensure it's a TfidfVectorizer-like object
    if not isinstance(tfidf, TfidfVectorizer):
        if not hasattr(tfidf, "transform"):
            raise RuntimeError("Loaded tfidf.pkl does not look like a vectorizer (missing .transform).")
except Exception as e:
    tfidf = None
    _tfidf_err = e

# load classifier (XGBoost)
_model_file = _find_model_file()
best_model = None
_model_err = None
if _model_file:
    try:
        best_model = _load_pickle(_model_file)
    except Exception as e:
        _model_err = e
else:
    _model_err = FileNotFoundError("No model pickle found. Expected XGBoost.pkl")

'''
# load similarity matrices and train_matrix
try:
    user_sim = _load_pickle("user_sim.pkl")
except Exception as e:
    user_sim = None
    _user_sim_err = e
'''

try:
    item_sim = _load_pickle("item_sim.pkl")
except Exception as e:
    item_sim = None
    _item_sim_err = e

try:
    train_matrix = _load_pickle("train_matrix.pkl")
except Exception as e:
    train_matrix = None
    _train_matrix_err = e

# ---------- Recommendation functions ----------
'''
def user_based_recommend(user: str, top_k: int = 20, n_sim_users: int = 5) -> List[str]:
    """
    Return top_k item ids/names recommended by user-based collaborative filtering.
    Requires user_sim and train_matrix to be present.
    """
    if user_sim is None or train_matrix is None:
        raise RuntimeError("user_sim.pkl and train_matrix.pkl are required for user-based recommendations.")
    if user not in user_sim.index:
        return []
    sims = user_sim[user].sort_values(ascending=False).iloc[1:n_sim_users+1]
    candidates = pd.Series(0.0, index=train_matrix.columns)
    sim_sum = pd.Series(0.0, index=train_matrix.columns)
    for sim_user, sim_score in sims.items():
        user_ratings = train_matrix.loc[sim_user]
        mask = user_ratings > 0
        candidates[mask] += user_ratings[mask] * sim_score
        sim_sum[mask] += sim_score
    scores = candidates / (sim_sum + 1e-9)
    # remove already rated
    if user in train_matrix.index:
        scores[train_matrix.loc[user] > 0] = 0
    return scores.sort_values(ascending=False).head(top_k).index.tolist()
'''

def item_based_recommend(user: str, top_k: int = 20, n_sim_items: int = 5) -> List[str]:
    """
    Return top_k item ids/names recommended by item-based collaborative filtering.
    Requires item_sim and train_matrix to be present.
    """
    if item_sim is None or train_matrix is None:
        raise RuntimeError("item_sim.pkl and train_matrix.pkl are required for item-based recommendations.")
    if user not in train_matrix.index:
        return []
    user_ratings = train_matrix.loc[user]
    scores = pd.Series(0.0, index=train_matrix.columns)
    for item, rating in user_ratings[user_ratings > 0].items():
        if item not in item_sim.columns:
            continue
        sims = item_sim[item].sort_values(ascending=False).iloc[1:n_sim_items+1]
        scores = scores.add(sims * rating, fill_value=0)
    scores[user_ratings > 0] = 0
    return scores.sort_values(ascending=False).head(top_k).index.tolist()

def recommend_top5_for_user(username: str, top_k: int = 5, allow_fallback: bool = True) -> List[str]:
    """
    Hybrid recommender wrapper. Returns up to top_k product names/ids.
    Accepts either `top_k` or `n` as kwarg if callers use that name.
    """
    ub = []
    ib = []
    '''
    try:
        ub = user_based_recommend(username, top_k=top_k)
    except Exception:
        ub = []
    '''
    try:
        ib = item_based_recommend(username, top_k=top_k)
    except Exception:
        ib = []
    items = list(dict.fromkeys(ub + ib))
    # if empty and fallback allowed, try returning popular items from train_matrix
    if not items and allow_fallback and train_matrix is not None and train_matrix.shape[1] > 0:
        pop = train_matrix.sum(axis=0).sort_values(ascending=False).head(top_k).index.tolist()
        items = pop
    return items[:top_k]

# make sure import from module finds recommend_top5_for_user regardless of name
recommend_top5_for_user.__doc__ = recommend_top5_for_user.__doc__ + "\n\n"


# Expose simple API
__all__ = [
    "recommend_top5_for_user"
]
