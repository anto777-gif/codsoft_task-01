

import re
import ast
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
import joblib

GENRES_FILE = "movies_genres.csv"
OVERVIEW_FILE = "movies_overview.csv"


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_first_genre_id(genre_ids_str):
    """genre_ids arrives as a string like '[18, 80]' - take the first id."""
    try:
        ids = ast.literal_eval(str(genre_ids_str))
        if isinstance(ids, list) and len(ids) > 0:
            return ids[0]
    except (ValueError, SyntaxError):
        pass
    return None


def main():
    print("Loading data...")
    genres_df = pd.read_csv(GENRES_FILE)          # columns: id, name
    movies_df = pd.read_csv(OVERVIEW_FILE)        # columns: title, overview, genre_ids

    # Map genre id -> genre name
    id_to_name = dict(zip(genres_df["id"], genres_df["name"]))

    # Extract the primary (first) genre id for each movie, then map to its name
    movies_df["primary_genre_id"] = movies_df["genre_ids"].apply(parse_first_genre_id)
    movies_df["genre"] = movies_df["primary_genre_id"].map(id_to_name)

    # Drop rows with missing overview or genre
    movies_df = movies_df.dropna(subset=["overview", "genre"])
    movies_df["clean_overview"] = movies_df["overview"].apply(clean_text)

    print(f"Total usable movies: {len(movies_df)}")
    print("Genre distribution:")
    print(movies_df["genre"].value_counts())

    # Encode genre labels
    le = LabelEncoder()
    y = le.fit_transform(movies_df["genre"])

    # Split for validation
    X_train, X_val, y_train, y_val = train_test_split(
        movies_df["clean_overview"], y, test_size=0.2, random_state=42, stratify=y
    )

    # TF-IDF vectorization
    print("\nVectorizing text (TF-IDF)...")
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")
    X_train_vec = tfidf.fit_transform(X_train)
    X_val_vec = tfidf.transform(X_val)

    # Try a few models, keep the best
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
    print(classification_report(
        y_val, best_model.predict(X_val_vec),
        target_names=le.classes_, zero_division=0
    ))

    # Save model + vectorizer + label encoder for later use
    joblib.dump(best_model, "genre_model.pkl")
    joblib.dump(tfidf, "tfidf_vectorizer.pkl")
    joblib.dump(le, "label_encoder.pkl")
    print("\nSaved model, vectorizer, and label encoder to disk.")

    # Try it on a couple of custom plot summaries
    samples = [
        "A group of astronauts travel through a wormhole to save humanity from a dying earth.",
        "Two best friends start a small bakery and fall in love while running the business.",
    ]
    samples_clean = [clean_text(s) for s in samples]
    samples_vec = tfidf.transform(samples_clean)
    preds = le.inverse_transform(best_model.predict(samples_vec))
    for s, p in zip(samples, preds):
        print(f"\n'{s}' -> predicted genre: {p}")

    # ------------------------------------------------------------------
    # Interactive mode: let the user type their own plot summary
    # ------------------------------------------------------------------
    print("\n--- Try it yourself! ---")
    print("Type a movie plot summary and press Enter to see the predicted genre.")
    print("Type 'exit' to quit.\n")

    while True:
        user_input = input("Enter plot summary: ")
        if user_input.strip().lower() == "exit":
            print("Goodbye!")
            break
        if not user_input.strip():
            print("Please type something (or 'exit' to quit).\n")
            continue

        cleaned = clean_text(user_input)
        vec = tfidf.transform([cleaned])
        prediction = le.inverse_transform(best_model.predict(vec))[0]
        print(f"Predicted genre: {prediction}\n")


if __name__ == "__main__":
    main()
    
