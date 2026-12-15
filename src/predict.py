# Sanity check: predict new tweets with the saved best model.
# python src/predict.py                       -> uses the examples below
# python src/predict.py "the flight was not good"   -> your own text

import sys

import joblib

from data_processing import clean_text

# Tweets written by me (not copied from the dataset). Replace or extend them with your own.
NEW_TEXTS = [
    "The boarding was smooth and the crew were so kind to every passenger.",
    "I waited five hours at the gate and nobody told us anything.",
    "Is there a direct flight from Nairobi to Dubai tomorrow morning?",
    "The seats were not comfortable and the food was not good.",
    "Wow, lost my bag again. Thanks a lot for the amazing service.",
]

model = joblib.load("models/best_model.joblib")
texts = sys.argv[1:] or NEW_TEXTS

lines = []
for text in texts:
    prediction = model.predict([clean_text(text)])[0]
    lines.append(f"{prediction:<9} | {text}")
    print(f"{prediction:<9} | {text}")

with open("results/sanity_checks.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
