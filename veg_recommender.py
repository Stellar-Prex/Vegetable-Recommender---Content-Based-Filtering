"""Nutrient-Specific Vegetable Recommendation System.

Implements a tripartite recommendation framework (Macronutrient, Micronutrient,
and Holistic engines) using Z-score standardization and cosine similarity.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

EngineType = Literal["macro", "micro", "holistic"]

MACRO_FEATURES: list[str] = [
    "energy_kcal",
    "water (g)",
    "protein (g)",
    "total fat (g)",
    "carbohydrates (g)",
    "fiber (g)",
    "sugars (g)",
]

MICRO_FEATURES: list[str] = [
    "calcium (mg)",
    "iron (mg)",
    "magnessium (mg)",
    "phosphorus (mg)",
    "potassium (mg)",
    "sodium (g)",
    "vitamin A (IU)",
    "vitamin C (mg)",
    "vitamin B1 (mg)",
    "vitamin B2 (mg)",
    "viatmin B3 (mg)",
    "vitamin B5 (mg)",
    "vitamin B6 (mg)",
    "vitamin E (mg)",
]

HOLISTIC_FEATURES: list[str] = MACRO_FEATURES + MICRO_FEATURES


def _clean_numeric_value(val: object) -> float:
    """Strip non-numeric characters from a cell and convert to float, or NaN."""
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        return float(val)
    text = str(val).strip()
    if not text or text in {"-", "NA", "N/A", "nan", "None"}:
        return np.nan
    cleaned = re.sub(r"[^0-9.\-]", "", text)
    if not cleaned or cleaned in {"-", ".", "-."}:
        return np.nan
    try:
        return float(cleaned)
    except ValueError:
        return np.nan


def load_and_preprocess(csv_path: str | Path = "vegetables.csv") -> pd.DataFrame:
    """Load vegetable nutrition data, clean types, split energy, and impute nulls.

    Steps:
    1. Read CSV and drop duplicate vegetable names (keeping first occurrence).
    2. Split 'energy (kcal/kJ)' on '/' to isolate 'energy_kcal' as float64.
    3. Clean non-numeric characters from nutrient columns and cast to float64.
    4. Perform median imputation for any missing numeric values.
    """
    df = pd.read_csv(csv_path)
    df["name"] = df["name"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["name"], keep="first").reset_index(drop=True)

    # Split dual "kcal/kJ" column to isolate energy_kcal
    energy_kcal = (
        df["energy (kcal/kJ)"]
        .astype(str)
        .str.split("/", n=1)
        .str[0]
        .map(_clean_numeric_value)
    )
    df.insert(1, "energy_kcal", energy_kcal)
    df = df.drop(columns=["energy (kcal/kJ)"])

    # Clean all nutrient columns to float64
    nutrient_cols = [col for col in df.columns if col != "name"]
    for col in nutrient_cols:
        if df[col].dtype == object:
            df[col] = df[col].map(_clean_numeric_value)
        df[col] = df[col].astype(np.float64)

    # Median imputation
    for col in nutrient_cols:
        if df[col].isna().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)

    return df


class VegetableRecommender:
    """Tripartite vegetable recommendation engine using Cosine Similarity."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df.copy()
        self.names = self.df["name"].tolist()
        self.similarity_matrices: dict[EngineType, pd.DataFrame] = {}
        self._build_engines()

    def _compute_similarity_df(self, features: list[str]) -> pd.DataFrame:
        scaler = StandardScaler()
        scaled = scaler.fit_transform(self.df[features])
        sim_matrix = cosine_similarity(scaled)
        return pd.DataFrame(sim_matrix, index=self.names, columns=self.names)

    def _build_engines(self) -> None:
        self.similarity_matrices["macro"] = self._compute_similarity_df(MACRO_FEATURES)
        self.similarity_matrices["micro"] = self._compute_similarity_df(MICRO_FEATURES)
        self.similarity_matrices["holistic"] = self._compute_similarity_df(HOLISTIC_FEATURES)

    def find_matching_vegetables(self, query: str) -> list[str]:
        """Return vegetable names matching query (case-insensitive substring)."""
        q = query.strip().lower()
        if not q:
            return []
        return [name for name in self.names if q in name.lower()]

    def recommend_vegetables_based_on_liking(
        self,
        vegetable_name: str,
        engine: EngineType = "holistic",
        top_n: int = 5,
    ) -> pd.DataFrame:
        """Return the Top-N most nutritionally similar vegetables.

        If exact vegetable_name is not found, attempts a case-insensitive exact match,
        or raises/returns a graceful message if not present in the dataset.
        """
        if engine not in self.similarity_matrices:
            raise ValueError(f"Unknown engine '{engine}'. Choose from: macro, micro, holistic.")

        sim_df = self.similarity_matrices[engine]

        # Exact or case-insensitive exact match
        target = None
        if vegetable_name in sim_df.index:
            target = vegetable_name
        else:
            lower_map = {n.lower(): n for n in sim_df.index}
            if vegetable_name.strip().lower() in lower_map:
                target = lower_map[vegetable_name.strip().lower()]

        if target is None:
            suggestions = self.find_matching_vegetables(vegetable_name)
            if suggestions:
                raise KeyError(
                    f"'{vegetable_name}' not found exactly. Did you mean one of: {suggestions[:5]}?"
                )
            raise KeyError(f"Vegetable '{vegetable_name}' was not found in the dataset.")

        scores = sim_df.loc[target].drop(labels=[target]).sort_values(ascending=False)
        top_scores = scores.head(top_n)

        result = pd.DataFrame(
            {
                "vegetable": top_scores.index,
                "similarity_score": top_scores.values.round(4),
                "engine": engine,
                "query": target,
            }
        )
        return result


def recommend_vegetables_based_on_liking(
    recommender: VegetableRecommender,
    vegetable_name: str,
    engine: EngineType = "holistic",
    top_n: int = 5,
) -> pd.DataFrame | str:
    """Safe wrapper that returns Top-N recommendations or a graceful error message."""
    try:
        return recommender.recommend_vegetables_based_on_liking(
            vegetable_name=vegetable_name,
            engine=engine,
            top_n=top_n,
        )
    except (KeyError, ValueError) as exc:
        return f"Recommendation unavailable: {exc}"
