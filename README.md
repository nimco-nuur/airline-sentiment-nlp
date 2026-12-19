# Airline Tweet Sentiment Classification (TF-IDF, Word2Vec)

**Task type:** Classification (3 classes: `negative`, `neutral`, `positive`)


This project predicts the sentiment of tweets written to US airlines. I cleaned the raw tweets,
compared five approaches on the same train/test split, tuned settings with cross-validation on the
training data only, and selected **TF-IDF + Logistic Regression** as the best model using **macro F1**.

## Dataset

- **Name:** Twitter US Airline Sentiment (Crowdflower / Figure Eight, tweets from February 2015)
- **Source:** https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment
  (also mirrored on Hugging Face as `osanseviero/twitter-airline-sentiment`)
- **License:** CC BY-NC-SA 4.0 (non-commercial, attribution required). Used here for education.
- **Size:** 14,640 raw tweets, **14,181 after cleaning**
- **Text column:** `text` | **Target column:** `airline_sentiment` (renamed to `label`)
- **Class counts after cleaning:** negative 9,062 (63.9%), neutral 2,934 (20.7%), positive 2,185 (15.4%)

## Cleaning and preprocessing

Done in code in `src/data_processing.py`:

1. Drop rows with missing text or label (none were missing).
2. Normalize labels and keep only `negative`, `neutral`, `positive`.
3. Decode HTML entities, remove links, remove `@mentions` (airline names), drop the `#` sign but keep the word, normalize spaces.
4. Remove empty texts.
5. Remove exact duplicates after cleaning (346 rows) and near-duplicates that differ only in capital letters or punctuation (113 rows). This is done **before the split**. In total 459 rows were removed.

Then in `src/train.py`:

- Stratified **80/20 split** (11,344 train / 2,837 test) **before** any vectorizer is fitted.
- Vectorizers are fitted on the training text only (the whole pipeline is refitted inside each CV fold).
- A custom token pattern keeps contractions such as `don't` as one token.

### Preprocessing comparison (5-fold CV on the training set, Logistic Regression, macro F1)

| Preprocessing | CV macro F1 |
| --- | --- |
| Unigrams, keep all words | 0.723 |
| **Unigrams + bigrams, keep all words** | **0.737** |
| Unigrams, English stopwords removed (also removes "not") | 0.702 |
| Unigrams, stopwords removed but negations kept | 0.708 |

Bigrams were chosen for all TF-IDF approaches. Removing stopwords hurt, and it hurt most when "not" was removed.

### Tuning (5-fold CV on the training set only)

The regularization strength `C` was searched in {0.1, 0.5, 1, 2, 5} for Logistic Regression (best `C = 2`, CV macro F1 0.739)
and for Linear SVM (best `C = 1`, CV macro F1 0.732). The test set was never used for tuning.

## Approaches (same split, same preprocessing)

1. TF-IDF + Logistic Regression (`class_weight="balanced"`, tuned `C`)
2. TF-IDF + Multinomial Naive Bayes
3. TF-IDF + Complement Naive Bayes (made for imbalanced classes), researched independently
4. TF-IDF + Linear SVM (`class_weight="balanced"`, tuned `C`), researched independently
5. Average Word2Vec (trained on the training text only) + Random Forest (200 trees, balanced)

## Results (test set)

| Approach | Accuracy | Macro Precision | Macro Recall | Macro F1 | F1 negative | F1 neutral | F1 positive |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **TF-IDF + Logistic Regression** | 0.799 | 0.742 | 0.722 | **0.732** | 0.878 | 0.599 | 0.717 |
| TF-IDF + Linear SVM | 0.798 | 0.752 | 0.695 | 0.717 | 0.879 | 0.566 | 0.707 |
| Average Word2Vec + Random Forest | 0.732 | 0.667 | 0.638 | 0.650 | 0.824 | 0.540 | 0.586 |
| TF-IDF + Complement Naive Bayes | 0.710 | 0.754 | 0.480 | 0.501 | 0.822 | 0.213 | 0.468 |
| TF-IDF + Naive Bayes | 0.654 | 0.805 | 0.363 | 0.319 | 0.788 | 0.069 | 0.100 |

**Winner: TF-IDF + Logistic Regression.**
**Selection rule:** highest macro F1 on the test set. The data is imbalanced (63.9% negative), so accuracy can hide
a model that ignores the neutral and positive classes: plain Naive Bayes has accuracy 0.654, almost the same as always
answering "negative" (63.9%), and its macro F1 of 0.319 shows the problem. Macro F1 gives the three classes equal weight.

Only the best model is saved: `models/best_model.joblib` (a pipeline with its fitted vectorizer) and `models/vectorizer.joblib`.

## Example predictions on new text

These tweets were written by me and are not in the dataset:

| Prediction | Text |
| --- | --- |
| positive | The boarding was smooth and the crew were so kind to every passenger. |
| negative | I waited five hours at the gate and nobody told us anything. |
| neutral | Is there a direct flight from Nairobi to Dubai tomorrow morning? |
| negative | The seats were not comfortable and the food was not good. |
| positive (wrong) | Wow, lost my bag again. Thanks a lot for the amazing service. |

The last tweet is sarcastic and should be negative. The model is fooled by "thanks" and "amazing".

## How to run

```bash
python -m venv venv
venv\Scripts\activate            # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt

python src/download_data.py      # downloads dataset/Tweets.csv
python src/data_processing.py    # creates dataset/clean_tweets.csv
python src/train.py              # tunes and compares approaches, saves the best model
python src/evaluate.py           # metrics, confusion matrix, error analysis
python src/predict.py            # predictions on new text
python src/predict.py "the flight was not good"
```

## Project structure

```
airline-sentiment-nlp/
├── dataset/   Tweets.csv, clean_tweets.csv
├── src/       download_data.py, data_processing.py, train.py, evaluate.py, predict.py
├── models/    best_model.joblib, vectorizer.joblib
├── results/   comparison_table.csv, preprocessing_comparison.csv, tuning_C.csv, confusion_matrix.png,
│              error_analysis.txt, sanity_checks.txt, test_predictions.csv
├── README.md
└── project_paper.md
```

## Results summary and limitations

The best model reaches macro F1 0.732 and accuracy 0.799. It is very good at negative tweets (F1 0.878) and weaker on
neutral (0.599) and positive (0.717). Most mistakes are neutral tweets labeled negative or the reverse.

Limitations: the model reads word counts, so it does not understand sarcasm or mixed feelings. Neutral questions and
requests without sentiment words are often confused with complaints, and some human labels are debatable. The tweets are
from 2015 and cover six US airlines, so new slang or other regions may work worse. Only `C` was tuned; other settings
(n-gram range, vocabulary size) and transformer models were not explored.


## Web demo (optional)

```bash
uvicorn --app-dir src api:app --reload
```

Then open `frontend/index.html` in your browser and write a tweet.
API docs: http://127.0.0.1:8000/docs