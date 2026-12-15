# Airline Tweets Data Processing
# Cleans dataset/Tweets.csv into dataset/clean_tweets.csv.
# Run this first: python src/data_processing.py

import html
import re

import pandas as pd

RAW_PATH = "dataset/Tweets.csv"
CLEAN_PATH = "dataset/clean_tweets.csv"
VALID_LABELS = ["negative", "neutral", "positive"]


def clean_text(text):
    """Cleaning used for training AND for new texts in predict.py."""
    text = html.unescape(str(text))                    # &amp; -> &, &lt; -> <
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)  # remove links
    text = re.sub(r"@\w+", " ", text)                  # remove @mentions (airline names)
    text = text.replace("#", " ")                      # keep the hashtag word, drop the '#'
    return " ".join(text.split())                      # normalize spaces


def main():
    # --------------------------------
    # 1) Load + initial snapshot
    # --------------------------------
    df = pd.read_csv(RAW_PATH)
    df = df[["text", "airline_sentiment"]].rename(columns={"airline_sentiment": "label"})

    print("\n=== 1) INITIAL SNAPSHOT ===")
    print("Rows:", len(df), "| Columns:", df.columns.tolist())
    print("Missing text:", df["text"].isna().sum(), "| Missing label:", df["label"].isna().sum())
    print("Duplicate raw text:", df["text"].duplicated().sum())
    print("Median words per tweet:", df["text"].str.split().str.len().median())
    print("Labels:\n", df["label"].value_counts())

    # --------------------------------
    # 2) Drop rows with missing text or label
    # --------------------------------
    before = len(df)
    df = df.dropna(subset=["text", "label"])
    print("\n=== 2) DROP MISSING ===")
    print("Rows:", before, "->", len(df))

    # --------------------------------
    # 3) Normalize labels and keep only the 3 valid classes
    # --------------------------------
    df["label"] = df["label"].str.strip().str.lower()
    df = df[df["label"].isin(VALID_LABELS)]
    print("\n=== 3) NORMALIZE LABELS ===")
    print(df["label"].value_counts())

    # --------------------------------
    # 4) Clean the text (HTML, links, @mentions, hashtags, spaces)
    # We do NOT lowercase or remove words here: "not" must stay.
    # --------------------------------
    example_index = df["text"].str.contains("@").idxmax()
    print("\n=== 4) CLEAN TEXT ===")
    print("Before:", df.loc[example_index, "text"])
    df["text"] = df["text"].apply(clean_text)
    print("After: ", df.loc[example_index, "text"])

    # --------------------------------
    # 5) Remove empty texts (tweets that were only links or mentions)
    # --------------------------------
    before = len(df)
    df = df[df["text"].str.len() > 0]
    print("\n=== 5) REMOVE EMPTY TEXT ===")
    print("Rows:", before, "->", len(df))

    # --------------------------------
    # 6) Remove duplicates AFTER cleaning, BEFORE any train/test split
    # 6a) exact duplicates
    # 6b) near-duplicates: same words, different capital letters or punctuation
    #     (compare a normalized key: lowercase, letters and digits only)
    # --------------------------------
    before = len(df)
    df = df.drop_duplicates(subset=["text"])
    print("\n=== 6a) REMOVE EXACT DUPLICATES ===")
    print("Rows:", before, "->", len(df))

    before = len(df)
    key = df["text"].str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
    df = df[~key.duplicated()]
    print("\n=== 6b) REMOVE NEAR-DUPLICATES (case / punctuation only) ===")
    print("Rows:", before, "->", len(df))

    # --------------------------------
    # 7) Final snapshot + save
    # --------------------------------
    print("\n=== 7) FINAL SNAPSHOT ===")
    print("Rows:", len(df))
    print("Labels:", df["label"].value_counts().to_dict())
    print("Share per class (%):", (df["label"].value_counts(normalize=True) * 100).round(1).to_dict())
    df.to_csv(CLEAN_PATH, index=False)
    print("\nSaved", CLEAN_PATH)


if __name__ == "__main__":
    main()
