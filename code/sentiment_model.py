import os, json, pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix

IN_PATH = "../results/cleaned_reviews.csv"
OUT_DIR = "../results"

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(IN_PATH)

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    vec = TfidfVectorizer(stop_words="english", ngram_range=(1,2), min_df=1)
    Xtr = vec.fit_transform(X_train)
    Xte = vec.transform(X_test)

    results = {}

    # Naive Bayes
    nb = MultinomialNB().fit(Xtr, y_train)
    nb_pred = nb.predict(Xte)
    nb_rep = classification_report(y_test, nb_pred, output_dict=True, zero_division=0)
    results["naive_bayes"] = nb_rep

    # Linear SVM
    svm = LinearSVC().fit(Xtr, y_train)
    svm_pred = svm.predict(Xte)
    svm_rep = classification_report(y_test, svm_pred, output_dict=True, zero_division=0)
    results["linear_svm"] = svm_rep

    # Pick best by accuracy
    best_name, best_pred = ("linear_svm", svm_pred) if svm_rep["accuracy"] >= nb_rep["accuracy"] else ("naive_bayes", nb_pred)
    best_model = svm if best_name == "linear_svm" else nb

    # Metrics: human + JSON
    with open(f"{OUT_DIR}/metrics.txt", "w", encoding="utf-8") as f:
        for name, rep in results.items():
            f.write(f"{name}: acc={rep['accuracy']:.4f}, "
                    f"F1(pos)={rep.get('positive',{}).get('f1-score',np.nan):.4f}, "
                    f"F1(neg)={rep.get('negative',{}).get('f1-score',np.nan):.4f}\n")
    with open(f"{OUT_DIR}/metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Confusion matrix
    labels = sorted(df["label"].unique())
    cm = confusion_matrix(y_test, best_pred, labels=labels)
    plt.figure(figsize=(4,3))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels, cbar=False)
    plt.title(f"Confusion Matrix – {best_name}")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/confusion_matrix.png", dpi=150)
    plt.close()

    # Save model + vectorizer
    with open(f"{OUT_DIR}/model.pkl","wb") as f: pickle.dump(best_model, f)
    with open(f"{OUT_DIR}/vectorizer.pkl","wb") as f: pickle.dump(vec, f)

    print("Saved:")
    print(" - results/metrics.txt")
    print(" - results/metrics.json")
    print(" - results/confusion_matrix.png")
    print(" - results/model.pkl")
    print(" - results/vectorizer.pkl")
