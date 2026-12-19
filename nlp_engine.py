"""
nlp_engine.py
-------------
Information retrieval engine built with Scikit-learn (TF-IDF + Cosine Similarity)
and NumPy.

NOTE FOR ACADEMIC HONESTY:
This module does NOT train a neural network or generate new text from scratch.
It converts educational records and student queries into TF-IDF vectors and uses
cosine similarity to retrieve the most relevant matching records from the CSV dataset.
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class EducationalSearchEngine:
    """Offline TF-IDF + Cosine Similarity search engine over the CSV dataset."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df.reset_index(drop=True).copy()

        # Build a weighted searchable text corpus for each row.
        # Repeating topic and question increases relevance for direct queries.
        self.corpus: List[str] = (
            (self.df["topic"] + " ") * 3
            + (self.df["subject"] + " ") * 2
            + (self.df["question"] + " ") * 2
            + self.df["answer"]
            + " "
            + self.df["simple_explanation"]
            + " "
            + self.df["key_points"].str.replace("|", " ", regex=False)
        ).tolist()

        # Convert documents into TF-IDF numeric vectors (unigrams + bigrams)
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.corpus)

    def search(
        self,
        query: str,
        top_k: int = 3,
        subject_filter: Optional[str] = None,
        min_score: float = 0.08,
    ) -> List[Dict[str, object]]:
        """
        Find the top_k most relevant dataset rows for a student query.

        Returns a list of dicts containing the row data and similarity score (0.0 to 1.0).
        """
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return []

        query_vector = self.vectorizer.transform([cleaned_query])
        scores = cosine_similarity(query_vector, self.tfidf_matrix).flatten()

        # Apply optional subject filter by zeroing out non-matching subjects
        if subject_filter and subject_filter != "All Subjects":
            subject_mask = (self.df["subject"] == subject_filter).to_numpy()
            scores = np.where(subject_mask, scores, -1.0)

        # Rank scores from highest to lowest using NumPy
        ranked_indices = np.argsort(scores)[::-1]

        results: List[Dict[str, object]] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score < min_score:
                break
            row_dict = self.df.iloc[int(idx)].to_dict()
            row_dict["similarity"] = round(score, 4)
            row_dict["similarity_pct"] = int(round(min(score * 100, 100)))
            results.append(row_dict)
            if len(results) >= top_k:
                break

        return results

    def find_exact_or_best_topic(
        self,
        topic_query: str,
        subject_filter: Optional[str] = None,
        min_score: float = 0.12,
    ) -> Optional[Dict[str, object]]:
        """
        Match a student-entered topic name using exact substring check first,
        then falling back to TF-IDF cosine similarity.
        """
        cleaned = (topic_query or "").strip()
        if not cleaned:
            return None

        subset = self.df
        if subject_filter and subject_filter != "All Subjects":
            subset = subset[subset["subject"] == subject_filter]

        # Exact case-insensitive match on topic name
        exact = subset[subset["topic"].str.lower() == cleaned.lower()]
        if not exact.empty:
            row = exact.iloc[0].to_dict()
            row["similarity"] = 1.0
            row["similarity_pct"] = 100
            return row

        # Otherwise use TF-IDF cosine similarity
        matches = self.search(
            cleaned,
            top_k=1,
            subject_filter=subject_filter,
            min_score=min_score,
        )
        return matches[0] if matches else None

    def get_related_topics(
        self,
        topic_name: str,
        top_k: int = 3,
    ) -> List[Dict[str, object]]:
        """Return related topics excluding the exact same topic."""
        matches = self.search(topic_name, top_k=top_k + 2, min_score=0.05)
        related = [
            m for m in matches if m["topic"].lower() != (topic_name or "").strip().lower()
        ]
        return related[:top_k]
