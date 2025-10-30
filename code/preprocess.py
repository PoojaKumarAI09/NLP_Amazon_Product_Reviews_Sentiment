import os
import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# -----------------------------
# Config
# -----------------------------
DATA_MAIN = "../data/amazon_reviews.csv"       # full dataset you’ll add later
DATA_FALLBACK = "../data/amazon_sample.csv"    # tiny starter (provided)
OUT_PATH = "../results/cleaned_reviews.csv"

# -----------------------------
# NLTK Setup
# -----------------------------
def ensure_nltk():
    """
    Ensure NLTK resources are available. Downloads once if missing.
    """
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords")
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet")
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt")

# -----------------------------
# File selection & validation
# -----------------------------
def valid_csv(path: str) -> bool:
    """Return True if file exists and is non-empty."""
    return os.path.exists(path) and os.path.getsize(path) > 0

def has_required_columns(path: str) -> bool:
    """Check if CSV has at least columns: text,label (reads 1 row)."""
    try:
        df = pd.read_csv(path, nrows=1)
        return {"text", "label"}.issubset(df.columns)
    except Exception:
        return False

def pick_data_path() -> str:
    """
    Prefer DATA_MAIN if it exists, is non-empty, and has columns {text,label}.
    Otherwise fall back to DATA_FALLBACK with same checks.
    """
    if valid_csv(DATA_MAIN) and has_required_columns(DATA_MAIN):
        return DATA_MAIN
    if valid_csv(DATA_MAIN) and not has_required_columns(DATA_MAIN):
        print(f"[warn] {DATA_MAIN} exists but lacks required columns 'text,label'. Falling back to sample.")
    elif not valid_csv(DATA_MAIN):
        print(f"[info] {DATA_MAIN} missing or empty. Falling back to sample.")

    if valid_csv(DATA_FALLBACK) and has_required_columns(DATA_FALLBACK):
        return DATA_FALLBACK

    raise FileNotFoundError(
        "No valid CSV found. Ensure one of these exists and has columns 'text,label':\n"
        f" - {DATA_MAIN}\n - {DATA_FALLBACK}"
    )

# -----------------------------
# Text processing helpers
# -----------------------------
_URL_RE = re.compile(r"http\S+|www\S+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")

def clean_text(s: str) -> str:
    s = str(s).lower()
    s = _URL_RE.sub(" ", s)
    s = _NON_ALNUM_RE.sub(" ", s)
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    return s

def lemmatize_tokens(tokens):
    wnl = WordNetLemmatizer()
    return [wnl.lemmatize(t) for t in tokens]

def normalize_label(lbl: str) -> str:
    """
    Normalize labels to 'positive' / 'negative'.
    Supports common variants like 1/0, pos/neg, positive/negative, etc.
    Unrecognized labels are returned as-is (will be filtered later).
    """
    if lbl is None:
        return ""
    l = str(lbl).strip().lower()
    mapping = {
        "pos": "positive", "positive": "positive", "1": "positive", "true": "positive", "yes": "positive",
        "neg": "negative", "negative": "negative", "0": "negative", "false": "negative", "no": "negative",
    }
    return mapping.get(l, l)

# -----------------------------
# Main
# -----------------------------
def main():
    os.makedirs("../results", exist_ok=True)
    ensure_nltk()

    # Decide which CSV to use
    path = pick_data_path()
    print(f"[info] Using data file: {path}")

    df = pd.read_csv(path)
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError("Input CSV must have columns: text,label")

    # Normalize labels first
    df["label"] = df["label"].map(normalize_label)

    # Build stopword set once
    sw = set(stopwords.words("english"))

    cleaned_texts = []
    kept_labels = []

    for txt, lbl in zip(df["text"].astype(str), df["label"].astype(str)):
        c = clean_text(txt)
        tokens = [t for t in c.split() if t not in sw and len(t) > 2]
        lemmas = lemmatize_tokens(tokens)
        cleaned_texts.append(" ".join(lemmas))
        kept_labels.append(lbl)

    out = pd.DataFrame({"text": cleaned_texts, "label": kept_labels})
    # Keep only positive/negative rows
    out = out[out["label"].isin(["positive", "negative"])].dropna()

    out.to_csv(OUT_PATH, index=False, encoding="utf-8")
    print(f"[ok] Saved cleaned dataset: {OUT_PATH}  rows={len(out)}")

if __name__ == "__main__":
    main()
