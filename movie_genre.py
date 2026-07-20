

import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
import joblib


def load_data(path, has_genre=True):

    rows = []
    with  open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(" ::: ")
            if has_genre and len(parts) == 4:
                _, title, genre, desc = parts
                rows.append({"title": title, "genre": genre.strip(), "description": desc})
            elif not has_genre and len(parts) == 3:
                _, title, desc = parts
                rows.append({"title": title, "description": desc})
    return pd.DataFrame(rows)


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    print("Loading data...")
    train_df = load_data("train_data.txt", has_genre=True)
    train_df["clean_desc"] = train_df["description"].apply(clean_text)


    le = LabelEncoder()
    y = le.fit_transform(train_df["genre"])

    
    X_train, X_val, y_train, y_val = train_test_split(
        train_df["clean_desc"], y, test_size=0.2, random_state=42, stratify=y
    )

    
    print("Vectorizing text (TF-IDF)...")
    tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")
    X_train_vec = tfidf.fit_transform(X_train)
    X_val_vec = tfidf.transform(X_val)

    
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Naive Bayes": MultinomialNB(),
        "Linear SVM": LinearSVC(),
    }

    best_model, best_acc, best_name = None, 0, None
    for name, model in models.items():
        model.fit(X_train_vec, y_train)
        preds = model.predict(X_val_vec)
        acc = accuracy_score(y_val, preds)
        print(f"{name}: validation accuracy = {acc:.4f}")
        if acc > best_acc:
            best_acc, best_model, best_name = acc, model, name

    print(f"\nBest model: {best_name} (accuracy = {best_acc:.4f})")
    print("\nClassification report on validation set:")
    print(classification_report(y_val, best_model.predict(X_val_vec), target_names=le.classes_))

    
    joblib.dump(best_model, "genre_model.pkl")
    joblib.dump(tfidf, "tfidf_vectorizer.pkl")
    joblib.dump(le, "label_encoder.pkl")
    print("\nSaved model, vectorizer, and label encoder to disk.")

    
    try:
        test_df = load_data("test_data.txt", has_genre=False)
        test_df["clean_desc"] = test_df["description"].apply(clean_text)
        test_vec = tfidf.transform(test_df["clean_desc"])
        test_preds = le.inverse_transform(best_model.predict(test_vec))
        test_df["predicted_genre"] = test_preds
        test_df.to_csv("test_predictions.csv", index=False)
        print("Saved predictions on test_data.txt -> test_predictions.csv")
    except FileNotFoundError:
        print("test_data.txt not found, skipping test-set prediction.")


if __name__ == "__main__":
    main()
    samples = [...]