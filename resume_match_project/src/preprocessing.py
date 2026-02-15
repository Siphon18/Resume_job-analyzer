"""
Text Preprocessing Module
=========================
Provides reusable NLP preprocessing functions for the Resume-Job Match Predictor.

Pipeline:
    1. Lowercasing
    2. Remove HTML tags
    3. Remove punctuation & special characters
    4. Tokenize (fast regex-based)
    5. Remove stopwords
    6. Lemmatize
    7. Remove extra whitespace
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK data (only needed once)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

# Initialize once for reuse
_lemmatizer = WordNetLemmatizer()
_stop_words = set(stopwords.words('english'))

# Pre-compiled regex patterns for speed
_HTML_RE = re.compile(r'<.*?>')
_URL_RE = re.compile(r'http\S+|www\.\S+')
_ALPHA_RE = re.compile(r'[a-z]+')  # fast tokenizer


def remove_html_tags(text: str) -> str:
    """Remove HTML tags from text."""
    return _HTML_RE.sub(' ', text)


def remove_urls(text: str) -> str:
    """Remove URLs from text."""
    return _URL_RE.sub(' ', text)


def preprocess_text(text: str) -> str:
    """
    Full NLP preprocessing pipeline.

    Parameters
    ----------
    text : str
        Raw text (resume or job description).

    Returns
    -------
    str
        Cleaned, lemmatized text ready for vectorization.

    Example
    -------
    >>> preprocess_text("  <b>Python</b> Developer with 3+ years!")
    'python developer year'
    """
    if not isinstance(text, str) or len(text.strip()) == 0:
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Remove HTML tags
    text = remove_html_tags(text)

    # 3. Remove URLs
    text = remove_urls(text)

    # 4. Fast tokenize: extract only alphabetic tokens (also removes punctuation)
    tokens = _ALPHA_RE.findall(text)

    # 5. Remove stopwords + lemmatize (single-pass)
    tokens = [
        _lemmatizer.lemmatize(t)
        for t in tokens
        if t not in _stop_words and len(t) > 1
    ]

    # 6. Rejoin
    return ' '.join(tokens)


# ---------------------------------------------------------------------------
# Quick test when run directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sample = """
    <p>Experienced <b>Python Developer</b> with 5+ years of experience in
    machine learning, data analysis, and web development. Proficient in
    TensorFlow, Scikit-learn, Flask, and Django.</p>
    """
    print("Original:", sample[:80], "...")
    print("Cleaned :", preprocess_text(sample))
