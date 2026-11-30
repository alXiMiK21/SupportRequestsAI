"""Text normalization shared by the baseline and feature extraction."""

import unicodedata


def normalize_text(text: str) -> str:
    """Normalize case and whitespace while preserving negations and error codes."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())
