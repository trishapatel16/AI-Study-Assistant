"""
data_loader.py
--------------
Loads and validates the educational CSV dataset using Pandas and NumPy.
Provides helper functions for filtering, statistics, and quiz sampling.
"""

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# Path to the mandatory educational CSV dataset
DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "educational_dataset.csv"

REQUIRED_COLUMNS = [
    "id",
    "subject",
    "topic",
    "difficulty",
    "question",
    "answer",
    "simple_explanation",
    "example",
    "key_points",
    "short_notes",
    "detailed_notes",
    "quiz_question",
    "option_a",
    "option_b",
    "option_c",
    "option_d",
    "correct_option",
    "quiz_explanation",
]


def load_dataset(csv_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Load the educational dataset from CSV and validate required columns.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If required columns are missing or the dataset is empty.
    """
    path = Path(csv_path) if csv_path else DATASET_PATH

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at '{path}'. "
            "Please make sure 'data/educational_dataset.csv' exists."
        )

    # keep_default_na=False ensures literal answers like "None" stay text instead of NaN
    df = pd.read_csv(path, encoding="utf-8", keep_default_na=False)

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {', '.join(missing)}"
        )

    if df.empty:
        raise ValueError("The educational dataset CSV is empty.")

    # Clean whitespace and replace unexpected nulls with empty strings safely
    text_columns = [c for c in REQUIRED_COLUMNS if c != "id"]
    for col in text_columns:
        df[col] = df[col].fillna("").astype(str).str.strip()

    df["id"] = pd.to_numeric(df["id"], errors="coerce").fillna(0).astype(int)
    df["correct_option"] = df["correct_option"].str.upper()

    return df


def get_subjects(df: pd.DataFrame) -> List[str]:
    """Return a sorted list of unique subjects in the dataset."""
    return sorted(df["subject"].dropna().unique().tolist())


def get_difficulties(df: pd.DataFrame) -> List[str]:
    """Return difficulty levels ordered logically."""
    order = ["Beginner", "Intermediate", "Advanced"]
    available = set(df["difficulty"].dropna().unique().tolist())
    ordered = [lvl for lvl in order if lvl in available]
    extras = sorted(available - set(order))
    return ordered + extras


def get_dataset_summary(df: pd.DataFrame) -> Dict[str, object]:
    """
    Calculate summary analytics for the dashboard using Pandas and NumPy.
    """
    subject_counts = df["subject"].value_counts()
    difficulty_counts = df["difficulty"].value_counts()

    # Use NumPy to compute average word length of answers
    answer_lengths = df["answer"].apply(lambda text: len(text.split())).to_numpy(dtype=float)
    avg_answer_words = float(np.mean(answer_lengths)) if answer_lengths.size > 0 else 0.0

    return {
        "total_records": int(len(df)),
        "total_subjects": int(df["subject"].nunique()),
        "total_topics": int(df["topic"].nunique()),
        "total_quizzes": int((df["quiz_question"].str.len() > 0).sum()),
        "avg_answer_words": round(avg_answer_words, 1),
        "subject_counts": subject_counts,
        "difficulty_counts": difficulty_counts,
    }


def filter_dataset(
    df: pd.DataFrame,
    subject: str = "All Subjects",
    difficulty: str = "All Levels",
    keyword: str = "",
) -> pd.DataFrame:
    """Filter dataset rows by subject, difficulty, and optional keyword."""
    filtered = df.copy()

    if subject and subject != "All Subjects":
        filtered = filtered[filtered["subject"] == subject]

    if difficulty and difficulty != "All Levels":
        filtered = filtered[filtered["difficulty"] == difficulty]

    if keyword and keyword.strip():
        kw = keyword.strip().lower()
        mask = (
            filtered["topic"].str.lower().str.contains(kw, na=False)
            | filtered["question"].str.lower().str.contains(kw, na=False)
            | filtered["answer"].str.lower().str.contains(kw, na=False)
            | filtered["subject"].str.lower().str.contains(kw, na=False)
        )
        filtered = filtered[mask]

    return filtered.reset_index(drop=True)


def parse_key_points(raw_text: str) -> List[str]:
    """Split pipe-separated key points into a clean list of bullet strings."""
    if not raw_text:
        return []
    return [point.strip() for point in raw_text.split("|") if point.strip()]


def build_quiz_items(
    df: pd.DataFrame,
    subject: str = "All Subjects",
    difficulty: str = "All Levels",
    num_questions: int = 5,
    seed: Optional[int] = None,
) -> List[Dict[str, object]]:
    """
    Sample multiple-choice quiz questions from the educational CSV dataset.
    Uses NumPy random generator for reproducible shuffling when a seed is given.
    """
    pool = filter_dataset(df, subject=subject, difficulty=difficulty)
    pool = pool[pool["quiz_question"].str.len() > 0]

    if pool.empty:
        return []

    sample_count = min(int(num_questions), len(pool))
    rng = np.random.default_rng(seed)
    chosen_indices = rng.choice(len(pool), size=sample_count, replace=False)

    items: List[Dict[str, object]] = []
    for idx in chosen_indices:
        row = pool.iloc[int(idx)]
        options = {
            "A": row["option_a"],
            "B": row["option_b"],
            "C": row["option_c"],
            "D": row["option_d"],
        }
        items.append(
            {
                "id": int(row["id"]),
                "subject": row["subject"],
                "topic": row["topic"],
                "difficulty": row["difficulty"],
                "question": row["quiz_question"],
                "options": options,
                "correct_option": row["correct_option"],
                "explanation": row["quiz_explanation"],
                "source": "Dataset Quiz Bank",
            }
        )
    return items
