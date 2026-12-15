# Evaluate the best model: per-class metrics, confusion matrix, error analysis.
# Run after train.py:  python src/evaluate.py

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

LABELS = ["negative", "neutral", "positive"]

results = pd.read_csv("results/test_predictions.csv")
y_true, y_pred = results["true"], results["predicted"]

print("Best model:", results["model"].iloc[0])
print("\n=== CLASSIFICATION REPORT (Precision, Recall, F1 per class) ===")
print(classification_report(y_true, y_pred, labels=LABELS, digits=3))

# --------------------------------
# Confusion matrix: rows = actual, columns = predicted
# --------------------------------
matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
print("=== CONFUSION MATRIX ===")
print(pd.DataFrame(matrix, index=["Actual: " + l for l in LABELS],
                   columns=["Pred: " + l for l in LABELS]))

fig, ax = plt.subplots(figsize=(5, 4))
ax.imshow(matrix, cmap="Blues")
ax.set_xticks(range(3)); ax.set_xticklabels(LABELS)
ax.set_yticks(range(3)); ax.set_yticklabels(LABELS)
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion matrix (best model)")
for i in range(3):
    for j in range(3):
        ax.text(j, i, matrix[i, j], ha="center", va="center",
                color="white" if matrix[i, j] > matrix.max() / 2 else "black")
plt.tight_layout()
plt.savefig("results/confusion_matrix.png", dpi=150)

# --------------------------------
# Error analysis: read at least 5 mistakes and look for a pattern
# --------------------------------
mistakes = results[results["true"] != results["predicted"]]
print("\n=== ERROR ANALYSIS ===")
print("Mistakes:", len(mistakes), "of", len(results))
print("Mistake types (actual -> predicted):")
print(mistakes.groupby(["true", "predicted"]).size().sort_values(ascending=False).to_string())

sample = mistakes.sample(n=min(12, len(mistakes)), random_state=42)
lines = []
for _, row in sample.iterrows():
    lines.append(f"actual={row['true']:<8} predicted={row['predicted']:<8} | {row['text']}")
print("\nTwelve mistakes to read (look for sarcasm, mixed feelings, negation, very short tweets):")
print("\n".join(lines))

with open("results/error_analysis.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("\nSaved results/confusion_matrix.png and results/error_analysis.txt")
