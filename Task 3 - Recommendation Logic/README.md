# Project 3 — AI Recommendation Logic

**DecodeLabs Industrial Training Kit | Batch 2026**

## Goal
Create a simple **recommendation system** based on user preferences — not
random suggestions, but **Pattern Alignment** between a user's taste and each
item's attributes.

## How It Works
1. **Items** — every movie is represented as a *set of genre tags* (`movies.csv`).
2. **User input** — the user enters the genres they like.
3. **Similarity matching** — each movie gets a **similarity score** against the user's taste:
   - **Jaccard Similarity** = `|A ∩ B| / |A ∪ B|` (overlap of genre sets)
   - **Cosine Similarity** on binary genre vectors (tie-breaker)
4. **Output** — the top-N highest-scoring movies are displayed as recommendations.

## Key Concepts Demonstrated
- Logic building & pattern matching
- Similarity scoring (Jaccard + Cosine)
- Recommendation-system fundamentals (content-based filtering)
- Clean, dependency-free Python (uses only the standard library)

## How to Run
```bash
python recommendation_system.py          # interactive: type your genres
python recommendation_system.py --demo   # runs built-in sample preferences
```

## Example
```
Your preferences : sci-fi, action
#  Title                 Match %   Matched genres
1  The Matrix             100.0%   action, sci-fi
2  Avengers: Endgame       50.0%   action, sci-fi
3  Inception               50.0%   action, sci-fi
```

## Customising
Edit `movies.csv` to add your own items. Format:
```
title,genres
My Movie,genre1|genre2|genre3
```
