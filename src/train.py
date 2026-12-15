# Train and compare approaches on the SAME split, then save the best model.
# Run after data_processing.py:  python src/train.py

import re
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore", category=UserWarning)

try:
    from gensim.models import Word2Vec
    HAS_GENSIM = True
except ImportError:
    HAS_GENSIM = False

DATA_PATH = "dataset/clean_tweets.csv"
MODEL_PATH = "models/best_model.joblib"
VECTORIZER_PATH = "models/vectorizer.joblib"
RANDOM_STATE = 42
LABELS = ["negative", "neutral", "positive"]
# keeps words like "don't" as one token (the default pattern would cut it to "don")
TOKEN_PATTERN = r"(?u)\b\w[\w']*\b"
NEGATIONS = {"not", "no", "nor", "never", "cannot"}


def make_tfidf(ngram_range=(1, 1), stop_words=None):
    return TfidfVectorizer(lowercase=True, ngram_range=ngram_range,
                           stop_words=stop_words, token_pattern=TOKEN_PATTERN)


class AverageWord2Vec(BaseEstimator, TransformerMixin):
    """Trains Word2Vec on the text it is fitted on (training text only),
    then represents each tweet as the average of its word vectors."""

    def __init__(self, vector_size=100, epochs=15, random_state=RANDOM_STATE):
        self.vector_size = vector_size
        self.epochs = epochs
        self.random_state = random_state

    @staticmethod
    def _tokens(text):
        return re.findall(r"[a-z][a-z']*", text.lower())

    def fit(self, X, y=None):
        sentences = [self._tokens(t) for t in X]
        self.w2v_ = Word2Vec(sentences, vector_size=self.vector_size, window=5, min_count=2,
                             workers=1, epochs=self.epochs, seed=self.random_state)
        return self

    def transform(self, X):
        vectors = []
        for text in X:
            words = [w for w in self._tokens(text) if w in self.w2v_.wv]
            vectors.append(np.mean(self.w2v_.wv[words], axis=0) if words
                           else np.zeros(self.vector_size))
        return np.array(vectors)


def evaluate(y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Macro Precision": precision.mean(),
        "Macro Recall": recall.mean(),
        "Macro F1": f1.mean(),
        "F1 negative": f1[0], "F1 neutral": f1[1], "F1 positive": f1[2],
        "Recall neutral": recall[1], "Recall positive": recall[2],
    }


# --------------------------------
# 1) Load the clean dataset
# --------------------------------
df = pd.read_csv(DATA_PATH)
print("\n=== 1) LOAD THE CLEAN DATASET ===")
print("Rows:", len(df), "| Duplicate text:", df["text"].duplicated().sum())
print("Labels:", df["label"].value_counts().to_dict())

# --------------------------------
# 2) Stratified train/test split BEFORE any vectorizer is fitted
# --------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=RANDOM_STATE, stratify=df["label"])
print("\n=== 2) STRATIFIED TRAIN/TEST SPLIT (80/20) ===")
print("Training:", len(X_train), "| Test:", len(X_test))

# --------------------------------
# 3) Preprocessing comparison (5-fold CV on TRAINING data only)
# Same model (Logistic Regression), different text choices.
# The test set is NOT used to choose the preprocessing.
# --------------------------------
print("\n=== 3) PREPROCESSING COMPARISON (CV on training data, macro F1) ===")
print("'not' in sklearn english stop list:", "not" in ENGLISH_STOP_WORDS)
stop_keep_negations = sorted(ENGLISH_STOP_WORDS - NEGATIONS)
prep_options = {
    "unigrams, keep all words": dict(ngram_range=(1, 1), stop_words=None),
    "unigrams + bigrams, keep all words": dict(ngram_range=(1, 2), stop_words=None),
    "unigrams, english stopwords (removes 'not')": dict(ngram_range=(1, 1), stop_words="english"),
    "unigrams, stopwords but KEEP negations": dict(ngram_range=(1, 1), stop_words=stop_keep_negations),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
prep_rows = []
for name, options in prep_options.items():
    model = Pipeline([("features", make_tfidf(**options)),
                      ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))])
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
    prep_rows.append({"Preprocessing": name, "CV Macro F1": round(scores.mean(), 4),
                      "Std": round(scores.std(), 4)})
prep_df = pd.DataFrame(prep_rows)
print(prep_df.to_string(index=False))
prep_df.to_csv("results/preprocessing_comparison.csv", index=False)

best_prep_name = prep_df.sort_values("CV Macro F1", ascending=False).iloc[0]["Preprocessing"]
BEST_PREP = prep_options[best_prep_name]
print("Chosen preprocessing for all approaches:", best_prep_name)

# --------------------------------
# 4) The approaches (same split, same preprocessing)
# --------------------------------
# Settings such as C are tuned with 5-fold CV on the TRAINING data only (never on the test set).
C_GRID = {"model__C": [0.1, 0.5, 1, 2, 5]}


def tuned(pipeline):
    return GridSearchCV(pipeline, C_GRID, cv=cv, scoring="f1_macro", n_jobs=-1)


approaches = {
    "TF-IDF + Logistic Regression": tuned(Pipeline([
        ("features", make_tfidf(**BEST_PREP)),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE))])),
    "TF-IDF + Naive Bayes": Pipeline([
        ("features", make_tfidf(**BEST_PREP)),
        ("model", MultinomialNB())]),
    "TF-IDF + Complement Naive Bayes": Pipeline([
        ("features", make_tfidf(**BEST_PREP)),
        ("model", ComplementNB())]),
    "TF-IDF + Linear SVM": tuned(Pipeline([
        ("features", make_tfidf(**BEST_PREP)),
        ("model", LinearSVC(class_weight="balanced", random_state=RANDOM_STATE))])),
}
if HAS_GENSIM:
    approaches["Average Word2Vec + Random Forest"] = Pipeline([
        ("features", AverageWord2Vec()),
        ("model", RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced",
                                         n_jobs=-1, random_state=RANDOM_STATE))])
else:
    print("\n(gensim not installed: Word2Vec approach skipped. Other 3 approaches are enough.)")

# --------------------------------
# 5) Train every approach and record the metrics on the test set
# --------------------------------
print("\n=== 4) TRAINING ===")
results, predictions = [], {}
tuning_rows = []
for name, model in approaches.items():
    model.fit(X_train, y_train)
    if isinstance(model, GridSearchCV):          # keep the best pipeline found on training CV
        print("  best C for", name, "=", model.best_params_["model__C"],
              "| CV macro F1 =", round(model.best_score_, 4))
        tuning_rows.append({"Approach": name, "Best C": model.best_params_["model__C"],
                            "CV macro F1": round(model.best_score_, 4)})
        model = approaches[name] = model.best_estimator_
    predictions[name] = model.predict(X_test)
    results.append({"Approach": name, **evaluate(y_test, predictions[name])})
    print("Trained:", name)

# --------------------------------
# 6) Comparison table + selection rule
# Rule: highest MACRO F1 on the test set. The classes are imbalanced (~63% negative),
# so accuracy hides weak neutral/positive results; macro F1 treats all 3 classes equally.
# --------------------------------
pd.DataFrame(tuning_rows).to_csv("results/tuning_C.csv", index=False)
table = pd.DataFrame(results).sort_values("Macro F1", ascending=False).round(3)
table.to_csv("results/comparison_table.csv", index=False)
print("\n=== 5) COMPARISON TABLE (test set) ===")
print(table.to_string(index=False))

best_name = table.iloc[0]["Approach"]
print("\nSELECTION RULE: highest macro F1 on the test set")
print("BEST MODEL:", best_name)

# --------------------------------
# 7) Save ONLY the best model (the pipeline includes its fitted vectorizer)
# --------------------------------
best_model = approaches[best_name]
joblib.dump(best_model, MODEL_PATH)
joblib.dump(best_model.named_steps["features"], VECTORIZER_PATH)
pd.DataFrame({"text": X_test, "true": y_test, "predicted": predictions[best_name],
              "model": best_name}).to_csv("results/test_predictions.csv", index=False)
print("Saved", MODEL_PATH, "and", VECTORIZER_PATH)
