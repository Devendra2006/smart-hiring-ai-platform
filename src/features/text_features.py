"""TF-IDF vectorizer helpers for SmartHire."""

from sklearn.feature_extraction.text import TfidfVectorizer


def create_tfidf_vectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    min_df=2
):
    """Create a TF-IDF vectorizer for resume/job matching."""

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=0.95,
        stop_words="english",
        sublinear_tf=True,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9+#.]*\b"
    )

    return vectorizer


def fit_tfidf(texts, vectorizer=None):
    """Fit TF-IDF on text data."""

    if vectorizer is None:
        vectorizer = create_tfidf_vectorizer()

    matrix = vectorizer.fit_transform(texts)

    return matrix, vectorizer


def transform_tfidf(texts, vectorizer):
    """Transform text using an already fitted TF-IDF vectorizer."""

    return vectorizer.transform(texts)