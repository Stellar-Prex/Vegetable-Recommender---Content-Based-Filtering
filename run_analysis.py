"""End-to-end execution, visualization, and validation script for the
Nutrient-Specific Vegetable Recommendation System.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from veg_recommender import (
    HOLISTIC_FEATURES,
    MACRO_FEATURES,
    MICRO_FEATURES,
    VegetableRecommender,
    load_and_preprocess,
    recommend_vegetables_based_on_liking,
)


def main() -> None:
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    print("=== B. Initial Assessment ===")
    raw_df = pd.read_csv("vegetables.csv")
    print(f"Raw shape: {raw_df.shape}")
    raw_df.info()

    print("\n=== C. Data Preprocessing & Median Imputation ===")
    clean_df = load_and_preprocess("vegetables.csv")
    print(f"Cleaned shape (after deduplication): {clean_df.shape}")
    print("Remaining nulls:", int(clean_df.isna().sum().sum()))
    print("Data types summary:\n", clean_df.dtypes.value_counts())

    print("\n=== D, E, F. Grouping, Scaling & Similarity Matrices ===")
    print(f"Macronutrient features ({len(MACRO_FEATURES)}): {MACRO_FEATURES}")
    print(f"Micronutrient features ({len(MICRO_FEATURES)}): {MICRO_FEATURES}")
    print(f"Holistic features ({len(HOLISTIC_FEATURES)}): all {len(HOLISTIC_FEATURES)} dimensions")

    recommender = VegetableRecommender(clean_df)

    # Visualization 1: Nutrient correlation heatmap
    plt.figure(figsize=(14, 11))
    corr = clean_df[HOLISTIC_FEATURES].corr()
    sns.heatmap(corr, cmap="coolwarm", center=0, linewidths=0.4)
    plt.title("Correlation Matrix Across 21 Nutritional Dimensions", fontsize=14, pad=12)
    plt.tight_layout()
    plt.savefig(output_dir / "nutrient_correlation_heatmap.png", dpi=150)
    plt.close()

    # Visualization 2: Side-by-side similarity heatmaps for 12 representative vegetables
    sample_vegs = [
        "Beet greens, raw",
        "Spinach, raw",
        "Kale, raw",
        "Tomatoes, red, ripe, raw",
        "Peppers, sweet, red, raw",
        "Peppers, sweet, green, raw",
        "Lettuce, cos or romaine, raw",
        "Lettuce, iceberg (includes crisphead types), raw",
        "Broccoli, raw",
        "Carrots, raw",
        "Potatoes, cooked without skin",
        "Lentils, cooked",
    ]
    short_labels = [v.split(",")[0] + (" (cooked)" if "cooked" in v else "") for v in sample_vegs]

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    for ax, engine, title in zip(
        axes,
        ["macro", "micro", "holistic"],
        ["Engine 1: Macronutrient", "Engine 2: Micronutrient", "Engine 3: Holistic"],
    ):
        sub_sim = recommender.similarity_matrices[engine].loc[sample_vegs, sample_vegs]
        sns.heatmap(
            sub_sim,
            ax=ax,
            cmap="YlGnBu",
            vmin=-0.5,
            vmax=1.0,
            xticklabels=short_labels,
            yticklabels=short_labels if engine == "macro" else False,
            cbar=(engine == "holistic"),
        )
        ax.set_title(title, fontsize=12)
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)

    plt.suptitle("Cosine Similarity Across Representative Vegetables", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "similarity_heatmaps.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Visualization 3: Top-5 recommendations comparison for Beet greens, raw & Tomatoes, red, ripe, raw
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, query in zip(axes, ["Beet greens, raw", "Tomatoes, red, ripe, raw"]):
        rows = []
        for engine in ["macro", "micro", "holistic"]:
            res = recommend_vegetables_based_on_liking(recommender, query, engine=engine, top_n=5)
            rows.append(res)
        combined = pd.concat(rows, ignore_index=True)
        sns.barplot(
            data=combined,
            y="vegetable",
            x="similarity_score",
            hue="engine",
            ax=ax,
            palette="viridis",
        )
        ax.set_title(f"Top Substitutes for '{query}'", fontsize=11)
        ax.set_xlabel("Cosine Similarity")
        ax.set_ylabel("")
        ax.set_xlim(0, 1.05)

    plt.tight_layout()
    plt.savefig(output_dir / "recommendation_comparison.png", dpi=150)
    plt.close()

    print("\n=== G. System Validation ===")
    queries = [
        ("Beet greens, raw", "macro"),
        ("Tomatoes, red, ripe, raw", "micro"),
        ("Peppers, sweet, green, raw", "holistic"),
        ("Lettuce, cos or romaine, raw", "holistic"),
        ("Peppers", "holistic"),
        ("Nonexistent Veggie", "holistic"),
    ]
    for veg, engine in queries:
        print(f"\nQuery: '{veg}' | Engine: {engine}")
        output = recommend_vegetables_based_on_liking(recommender, veg, engine=engine, top_n=5)
        print(output)


if __name__ == "__main__":
    main()
