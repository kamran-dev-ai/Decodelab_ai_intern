"""
Project 3 — AI Recommendation Logic
====================================
DecodeLabs | Industrial Training Kit (Batch 2026)

Goal:
    Create a simple recommendation system based on user preferences.

Idea (Pattern Alignment):
    We don't give "random suggestions". We represent every movie as a set of
    genre tags, take the user's preferred genres, and rank movies by a
    SIMILARITY SCORE between the user's taste and each movie.

    Similarity used:
      * Jaccard Similarity  = |A ∩ B| / |A ∪ B|   (overlap of genre sets)
      * Cosine Similarity   on binary genre vectors (tie-breaker / alt. view)

Run:
    python recommendation_system.py            # interactive
    python recommendation_system.py --demo     # runs a built-in example
"""

import csv
import math
import os
import sys


# ---------------------------------------------------------------------------
# 1. ITEM DATASET
# ---------------------------------------------------------------------------
def load_movies(csv_path="movies.csv"):
    """Load items (movies) and their genre attributes.

    Falls back to a small built-in catalogue if the CSV is missing so the
    script always runs.
    """
    if os.path.exists(csv_path):
        movies = []
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                genres = {g.strip().lower() for g in row["genres"].split("|") if g.strip()}
                movies.append({"title": row["title"], "genres": genres})
        return movies

    # Built-in fallback catalogue
    raw = [
        ("Inception", "sci-fi|thriller|action"),
        ("The Matrix", "sci-fi|action"),
        ("Interstellar", "sci-fi|drama|adventure"),
        ("The Notebook", "romance|drama"),
        ("Titanic", "romance|drama|history"),
        ("The Hangover", "comedy"),
        ("Step Brothers", "comedy"),
        ("The Conjuring", "horror|thriller"),
        ("Get Out", "horror|thriller|mystery"),
        ("Die Hard", "action|thriller"),
        ("Toy Story", "animation|comedy|family"),
        ("Finding Nemo", "animation|family|adventure"),
        ("Sherlock Holmes", "mystery|action|adventure"),
        ("La La Land", "romance|musical|drama"),
        ("Avengers: Endgame", "action|adventure|sci-fi"),
    ]
    return [{"title": t, "genres": {g.strip() for g in gs.split("|")}} for t, gs in raw]


# ---------------------------------------------------------------------------
# 2. SIMILARITY LOGIC (Pattern Matching)
# ---------------------------------------------------------------------------
def jaccard_similarity(set_a, set_b):
    """|A ∩ B| / |A ∪ B|  — 0 means nothing in common, 1 means identical."""
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union


def cosine_similarity(set_a, set_b):
    """Cosine similarity on binary genre vectors built from the shared vocabulary."""
    vocab = sorted(set_a | set_b)
    if not vocab:
        return 0.0
    vec_a = [1 if g in set_a else 0 for g in vocab]
    vec_b = [1 if g in set_b else 0 for g in vocab]
    dot = sum(x * y for x, y in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(x * x for x in vec_a))
    norm_b = math.sqrt(sum(y * y for y in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


# ---------------------------------------------------------------------------
# 3. RECOMMENDATION ENGINE
# ---------------------------------------------------------------------------
def recommend(user_genres, movies, top_n=5):
    """Score every movie against the user's preferences and rank them."""
    user_set = {g.strip().lower() for g in user_genres if g.strip()}
    scored = []
    for movie in movies:
        j = jaccard_similarity(user_set, movie["genres"])
        c = cosine_similarity(user_set, movie["genres"])
        if j > 0:  # only recommend items with at least some overlap
            scored.append({
                "title": movie["title"],
                "genres": sorted(movie["genres"]),
                "jaccard": j,
                "cosine": c,
                "matched": sorted(user_set & movie["genres"]),
            })
    # Rank by Jaccard, then cosine as a tie-breaker
    scored.sort(key=lambda m: (m["jaccard"], m["cosine"]), reverse=True)
    return scored[:top_n]


def display(recommendations, user_genres):
    print("\n" + "=" * 60)
    print(f"Your preferences : {', '.join(user_genres)}")
    print("=" * 60)
    if not recommendations:
        print("No matching recommendations found. Try different genres!")
        return
    print(f"{'#':<3}{'Title':<22}{'Match %':<10}{'Matched genres'}")
    print("-" * 60)
    for i, rec in enumerate(recommendations, 1):
        print(f"{i:<3}{rec['title']:<22}"
              f"{rec['jaccard'] * 100:>5.1f}%   "
              f"{', '.join(rec['matched'])}")
    print("-" * 60)
    print("Match % = Jaccard similarity between your taste and the movie's genres.")


# ---------------------------------------------------------------------------
# 4. USER INTERFACE
# ---------------------------------------------------------------------------
def available_genres(movies):
    genres = set()
    for m in movies:
        genres |= m["genres"]
    return sorted(genres)


def run_interactive(movies):
    print("\n🎬  AI MOVIE RECOMMENDER  🎬")
    print("Available genres:")
    print("  " + ", ".join(available_genres(movies)))
    raw = input("\nEnter genres you like (comma separated): ")
    user_genres = [g.strip() for g in raw.split(",") if g.strip()]
    if not user_genres:
        print("No genres entered. Exiting.")
        return
    recommendations = recommend(user_genres, movies, top_n=5)
    display(recommendations, user_genres)


def run_demo(movies):
    print("\n[DEMO MODE] Using sample preferences: sci-fi, action")
    user_genres = ["sci-fi", "action"]
    display(recommend(user_genres, movies, top_n=5), user_genres)

    print("\n[DEMO MODE] Using sample preferences: romance, drama")
    user_genres = ["romance", "drama"]
    display(recommend(user_genres, movies, top_n=5), user_genres)


def main():
    movies = load_movies()
    if "--demo" in sys.argv or not sys.stdin.isatty():
        run_demo(movies)
    else:
        run_interactive(movies)


if __name__ == "__main__":
    main()
