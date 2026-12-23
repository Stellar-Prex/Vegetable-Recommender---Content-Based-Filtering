<h1 align="center">Team Analytics Avengers</h1>

# Nutrient-Specific Vegetable Recommendation System

A data-driven dietary recommendation system that quantifies nutritional similarity across vegetables using Z-score standardization and cosine similarity. It helps users find direct vegetable substitutes tailored to macronutrients, micronutrients, or an overall holistic profile.

## Features & Tripartite Framework

The system builds three independent `StandardScaler` + `cosine_similarity` engines across 21 nutritional dimensions (94 unique vegetables after deduplicating repeated entries in `vegetables.csv`):

1. **Engine 1 — Macronutrient Lens (`macro`)**
   - Uses 7 features: `energy_kcal`, `water (g)`, `protein (g)`, `total fat (g)`, `carbohydrates (g)`, `fiber (g)`, `sugars (g)`.
   - Ideal for managing calorie intake or matching carb/protein/fiber profiles.
2. **Engine 2 — Micronutrient Lens (`micro`)**
   - Uses 14 features: `calcium (mg)`, `iron (mg)`, `magnessium (mg)`, `phosphorus (mg)`, `potassium (mg)`, `sodium (g)`, `vitamin A (IU)`, `vitamin C (mg)`, `vitamin B1 (mg)`, `vitamin B2 (mg)`, `viatmin B3 (mg)`, `vitamin B5 (mg)`, `vitamin B6 (mg)`, `vitamin E (mg)`.
   - Ideal for targeting specific vitamin or mineral profiles.
3. **Engine 3 — Holistic Lens (`holistic`)**
   - Combines all 21 macronutrient and micronutrient dimensions to find the closest overall nutritional match.

## Project Structure

- `vegetables.csv` — Raw dataset (96 rows, 22 columns).
- `veg_recommender.py` — Preprocessing (`load_and_preprocess`), `VegetableRecommender` class, and `recommend_vegetables_based_on_liking` query function.
- `run_analysis.py` — End-to-end pipeline script that prints data assessment summaries, generates visualizations in `outputs/`, and runs sample validation queries.
- `test_veg_recommender.py` — Unit tests verifying data cleaning, similarity matrix properties, ranking, and graceful handling of missing or ambiguous queries.
- `outputs/` — Generated charts:
  - `nutrient_correlation_heatmap.png`
  - `similarity_heatmaps.png`
  - `recommendation_comparison.png`

## Tech Stack

- **Python**
- **Data Manipulation:** Pandas, NumPy
- **Modeling:** Scikit-Learn (`StandardScaler`, `cosine_similarity`)
- **Visualization:** Matplotlib, Seaborn

## Usage

### Run the Analysis & Generate Visualizations

```bash
python3 run_analysis.py
```

### Run Unit Tests

```bash
python3 -m unittest test_veg_recommender.py -v
```

### Query Recommendations in Python

```python
from veg_recommender import (
    VegetableRecommender,
    load_and_preprocess,
    recommend_vegetables_based_on_liking,
)

df = load_and_preprocess("vegetables.csv")
recommender = VegetableRecommender(df)

# Macronutrient substitutes for Beet greens, raw
print(recommend_vegetables_based_on_liking(recommender, "Beet greens, raw", engine="macro", top_n=5))

# Micronutrient substitutes for Tomatoes, red, ripe, raw
print(recommend_vegetables_based_on_liking(recommender, "Tomatoes, red, ripe, raw", engine="micro", top_n=5))

# Ambiguous or missing items return helpful suggestions/messages
print(recommend_vegetables_based_on_liking(recommender, "Peppers", engine="holistic"))
```
