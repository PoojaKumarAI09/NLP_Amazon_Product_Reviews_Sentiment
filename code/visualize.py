import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter
from itertools import tee

IN_PATH = "../results/cleaned_reviews.csv"

def top_ngrams(texts, n=1, k=20):
    def ngrams(tokens, n):
        iters = tee(tokens, n)
        for i, it in enumerate(iters):
            for _ in range(i):
                next(it, None)
        return zip(*iters)
    counts = Counter()
    for t in texts:
        toks = t.split()
        grams = [" ".join(g) for g in ngrams(toks, n)]
        counts.update(grams)
    return counts.most_common(k)

def save_wordcloud(texts, out):
    wc = WordCloud(width=900, height=500, background_color="white").generate(" ".join(texts))
    plt.figure(figsize=(9,5))
    plt.imshow(wc, interpolation="bilinear"); plt.axis("off")
    plt.tight_layout(); plt.savefig(out, dpi=150); plt.close()

def save_bar(items, title, out):
    if not items: return
    terms, counts = zip(*items)
    plt.figure(figsize=(8,4))
    sns.barplot(x=list(counts), y=list(terms), orient="h")
    plt.title(title); plt.tight_layout(); plt.savefig(out, dpi=150); plt.close()

if __name__ == "__main__":
    os.makedirs("../results", exist_ok=True)
    df = pd.read_csv(IN_PATH)

    # Wordclouds
    save_wordcloud(df["text"], "../results/wordcloud_all.png")
    save_wordcloud(df[df["label"]=="positive"]["text"], "../results/wordcloud_positive.png")
    save_wordcloud(df[df["label"]=="negative"]["text"], "../results/wordcloud_negative.png")

    # Unigrams & bigrams
    save_bar(top_ngrams(df["text"], n=1, k=20), "Top Unigrams", "../results/top_unigrams.png")
    save_bar(top_ngrams(df["text"], n=2, k=20), "Top Bigrams", "../results/top_bigrams.png")

    print("Saved wordclouds and frequency plots to results/")
