"""Train-only majority and TF-IDF logistic regression classifiers."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from src.preprocessing.text import normalize_text
from src.schemas.result import Decision, make_decision


def _target_labels(taxonomy: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    return {"category": tuple(taxonomy["categories"]), "priority": tuple(taxonomy["priorities"])}


def _training_data(
    rows: Iterable[Mapping[str, Any]], target_labels: Mapping[str, tuple[str, ...]]
) -> tuple[list[str], dict[str, list[str]]]:
    texts: list[str] = []
    labels: dict[str, list[str]] = {target: [] for target in target_labels}
    for row in rows:
        if row.get("split", "train") != "train":
            raise ValueError("Baseline fitting accepts only the training split")
        raw_text = row.get("text")
        if not isinstance(raw_text, str) or not (text := normalize_text(raw_text)):
            raise ValueError("A training ticket must contain non-empty text")
        texts.append(text)
        for target, allowed in target_labels.items():
            label = row.get(target)
            if label not in allowed:
                raise ValueError(f"Invalid training {target}: {label!r}")
            labels[target].append(label)
    if not texts:
        raise ValueError("The training split contains no tickets")
    return texts, labels


def _unknown_input(taxonomy: Mapping[str, Any], branch: str) -> Decision:
    return make_decision(
        taxonomy,
        taxonomy["unknown_category"],
        taxonomy["unknown_priority"],
        branch=branch,
        explanation="Пустой текст обращения.",
        escalation_required=True,
        reason="empty_input",
    )


class MajorityTriage:
    """Predict each target's most frequent training label."""

    def __init__(self, taxonomy: Mapping[str, Any], config: Mapping[str, Any]):
        self.taxonomy = taxonomy
        self._labels = _target_labels(taxonomy)
        if set(config["targets"]) != set(self._labels) or config["tie_break"] != "taxonomy_order":
            raise ValueError("Majority requires category and priority with taxonomy-order tie breaking")
        self._frequencies: dict[str, dict[str, float]] | None = None

    def fit(self, rows: Iterable[Mapping[str, Any]]) -> MajorityTriage:
        texts, labels = _training_data(rows, self._labels)
        frequencies = {}
        for target, order in self._labels.items():
            counts = Counter(labels[target])
            frequencies[target] = {label: counts[label] / len(texts) for label in order}
        self._frequencies = frequencies
        return self

    def __call__(self, text: str) -> Decision:
        frequencies = self._frequencies
        if frequencies is None:
            raise RuntimeError("Fit the majority baseline before predicting")
        if not normalize_text(text):
            return _unknown_input(self.taxonomy, "majority")

        category = max(frequencies["category"], key=frequencies["category"].__getitem__)
        priority = max(frequencies["priority"], key=frequencies["priority"].__getitem__)
        return make_decision(
            self.taxonomy,
            category,
            priority,
            branch="majority",
            explanation="Для категории и приоритета выбраны самые частые метки train.",
            confidence=min(frequencies["category"][category], frequencies["priority"][priority]),
            escalation_required=priority in self.taxonomy["critical_priorities"],
            trace={"probabilities": {target: distribution.copy() for target, distribution in frequencies.items()}},
        )


class TfidfLogregTriage:
    """Share text features across two independent categorical classifiers."""

    def __init__(self, taxonomy: Mapping[str, Any], config: Mapping[str, Any], seed: int = 42):
        self.taxonomy = taxonomy
        self._labels = _target_labels(taxonomy)
        if (set(config["targets"]) != set(self._labels)
                or config["confidence"] != "minimum_selected_class_probability"):
            raise ValueError("TF-IDF requires category and priority with minimum probability confidence")
        self._word_options = dict(config["word_tfidf"])
        self._char_options = dict(config["character_tfidf"])
        self._solver_options = {**config["logistic_regression"], "random_state": seed}
        self._state: tuple[FeatureUnion | None, dict[str, LogisticRegression | str]] | None = None

    def fit(self, rows: Iterable[Mapping[str, Any]]) -> TfidfLogregTriage:
        texts, labels = _training_data(rows, self._labels)
        models: dict[str, LogisticRegression | str] = {}
        vectorizer = None
        features = None
        if any(len(set(target_labels)) > 1 for target_labels in labels.values()):
            vectorizers = []
            for name, options in (("word", self._word_options), ("character", self._char_options)):
                params = {**options, "ngram_range": tuple(options["ngram_range"]), "lowercase": False}
                if name == "word":
                    params["token_pattern"] = r"(?u)\b\w+\b"
                vectorizers.append((name, TfidfVectorizer(**params)))
            vectorizer = FeatureUnion(vectorizers)
            features = vectorizer.fit_transform(texts)

        for target, target_labels in labels.items():
            if len(set(target_labels)) == 1:
                models[target] = target_labels[0]
            else:
                models[target] = LogisticRegression(**self._solver_options).fit(features, target_labels)
        self._state = vectorizer, models
        return self

    def __call__(self, text: str) -> Decision:
        if self._state is None:
            raise RuntimeError("Fit the TF-IDF baseline before predicting")
        normalized = normalize_text(text)
        if not normalized:
            return _unknown_input(self.taxonomy, "tfidf_logreg")

        vectorizer, models = self._state
        features = vectorizer.transform([normalized]) if vectorizer is not None else None
        probabilities = {}
        for target, model in models.items():
            if isinstance(model, str):
                probabilities[target] = {model: 1.0}
            else:
                labels = model.classes_
                probabilities[target] = dict(zip(labels.tolist(), model.predict_proba(features)[0].tolist()))
        category = max(probabilities["category"], key=probabilities["category"].__getitem__)
        priority = max(probabilities["priority"], key=probabilities["priority"].__getitem__)
        confidence = min(probabilities["category"][category], probabilities["priority"][priority])
        return make_decision(
            self.taxonomy,
            category,
            priority,
            branch="tfidf_logreg",
            explanation="Метки с наибольшими вероятностями по TF-IDF и логистической регрессии.",
            confidence=confidence,
            escalation_required=priority in self.taxonomy["critical_priorities"],
            trace={"probabilities": probabilities},
        )
