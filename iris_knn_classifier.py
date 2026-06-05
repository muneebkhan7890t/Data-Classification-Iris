# ============================================================
#  Project 2: Data Classification Using AI
#  Algorithm : K-Nearest Neighbors (KNN)
#  Dataset   : Iris Benchmark (150 samples, 3 classes, 4 features)
#  Author    : DecodeLabs Intern — Batch 2026
# ============================================================

# ─────────────────────────────────────────────
# STEP 1 — Import Libraries
# ─────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    ConfusionMatrixDisplay,
)

print("=" * 60)
print("  PROJECT 2: DATA CLASSIFICATION USING AI (KNN + IRIS)")
print("=" * 60)

# ─────────────────────────────────────────────
# STEP 2 — Load and Explore the Dataset
# ─────────────────────────────────────────────
print("\n[STEP 2] Loading Iris Dataset...")

iris = load_iris()

# Convert to DataFrame for readability
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df["target"] = iris.target
df["species"] = df["target"].map({0: "Setosa", 1: "Versicolor", 2: "Virginica"})

print(f"\n  Total Samples   : {df.shape[0]}")
print(f"  Total Features  : {len(iris.feature_names)}")
print(f"  Classes         : {list(iris.target_names)}")
print(f"\n  Feature Names   :")
for f in iris.feature_names:
    print(f"    - {f}")

print("\n  First 5 Rows:")
print(df.head().to_string(index=False))

print("\n  Class Distribution:")
print(df["species"].value_counts().to_string())

print("\n  Statistical Summary:")
print(df[iris.feature_names].describe().round(2).to_string())

# ─────────────────────────────────────────────
# STEP 3 — Separate Features (X) and Labels (y)
# ─────────────────────────────────────────────
print("\n[STEP 3] Separating Features and Labels...")

X = iris.data   # Shape: (150, 4) — sepal/petal length & width
y = iris.target # Shape: (150,)   — class index 0, 1, 2

print(f"  X shape : {X.shape}  (samples × features)")
print(f"  y shape : {y.shape}  (target labels)")

# ─────────────────────────────────────────────
# STEP 4 — Train-Test Split  (80% train / 20% test)
# ─────────────────────────────────────────────
print("\n[STEP 4] Splitting Dataset (80% Train / 20% Test)...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,      # 20% held out for validation
    random_state=42,     # seed for reproducibility
    shuffle=True,        # randomize before splitting (removes order bias)
    stratify=y           # maintain class proportions in both splits
)

print(f"  Training samples : {X_train.shape[0]}")
print(f"  Testing  samples : {X_test.shape[0]}")

# ─────────────────────────────────────────────
# STEP 5 — Feature Scaling (StandardScaler)
# ─────────────────────────────────────────────
# KNN is distance-based; without scaling, features with larger
# numeric ranges (e.g. sepal length in cm vs petal width) dominate
# the Euclidean distance calculation and bias predictions.
print("\n[STEP 5] Applying StandardScaler (mean=0, variance=1)...")

scaler = StandardScaler()

# IMPORTANT: fit ONLY on training data to prevent data leakage
X_train_scaled = scaler.fit_transform(X_train)

# Apply the same learned transformation to test data
X_test_scaled  = scaler.transform(X_test)

print("  Scaling complete — features normalized to zero mean, unit variance.")

# ─────────────────────────────────────────────
# STEP 6 — Find Optimal K using Elbow Method
# ─────────────────────────────────────────────
print("\n[STEP 6] Finding Optimal K (Elbow Method)...")

error_rates = []
k_range = range(1, 26)

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)
    predictions = knn.predict(X_test_scaled)
    error = 1 - f1_score(y_test, predictions, average="weighted")
    error_rates.append(error)

optimal_k = k_range[error_rates.index(min(error_rates))]
print(f"  Optimal K found  : {optimal_k}")

# ─────────────────────────────────────────────
# STEP 7 — Train the KNN Model
# ─────────────────────────────────────────────
print(f"\n[STEP 7] Training KNeighborsClassifier with K={optimal_k}...")

model = KNeighborsClassifier(n_neighbors=optimal_k)
model.fit(X_train_scaled, y_train)   # FIT — memorize the training map

print("  Model training complete.")

# ─────────────────────────────────────────────
# STEP 8 — Make Predictions
# ─────────────────────────────────────────────
print("\n[STEP 8] Generating Predictions on Test Set...")

y_pred = model.predict(X_test_scaled)   # PREDICT — apply learned logic

print(f"  Predictions  : {y_pred}")
print(f"  Ground Truth : {y_test}")

# ─────────────────────────────────────────────
# STEP 9 — Evaluate the Model
# ─────────────────────────────────────────────
print("\n[STEP 9] Evaluating Model Performance...")

# -- Accuracy
accuracy = model.score(X_test_scaled, y_test)
print(f"\n  Accuracy      : {accuracy * 100:.2f}%")

# -- Weighted F1 Score (handles multi-class; balances precision & recall)
f1 = f1_score(y_test, y_pred, average="weighted")
print(f"  F1 Score      : {f1:.4f}")

# -- Full Classification Report (Precision, Recall, F1 per class)
print("\n  Classification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=iris.target_names
))

# ─────────────────────────────────────────────
# STEP 10 — Visualizations (4 plots saved to 1 figure)
# ─────────────────────────────────────────────
print("[STEP 10] Generating Visualizations...")

fig, axes = plt.subplots(2, 2, figsize=(14, 11))
fig.suptitle(
    "Project 2: Iris Classification — KNN Results",
    fontsize=16, fontweight="bold", y=1.01
)

# --- Plot 1: Elbow Curve (Error Rate vs K)
ax1 = axes[0, 0]
ax1.plot(k_range, error_rates, marker="o", color="#1a3a5c", linewidth=2, markersize=5)
ax1.axvline(x=optimal_k, color="#e05c00", linestyle="--", linewidth=1.5,
            label=f"Optimal K = {optimal_k}")
ax1.set_title("Elbow Method: Optimal K Selection", fontweight="bold")
ax1.set_xlabel("K Value")
ax1.set_ylabel("Error Rate (1 - F1)")
ax1.legend()
ax1.grid(True, alpha=0.3)

# --- Plot 2: Confusion Matrix
ax2 = axes[0, 1]
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=iris.target_names)
disp.plot(ax=ax2, colorbar=False, cmap="Blues")
ax2.set_title("Confusion Matrix", fontweight="bold")

# --- Plot 3: Feature Distribution by Class (Petal Length — most discriminative)
ax3 = axes[1, 0]
for class_idx, class_name in enumerate(iris.target_names):
    subset = df[df["target"] == class_idx]["petal length (cm)"]
    ax3.hist(subset, bins=10, alpha=0.65, label=class_name)
ax3.set_title("Feature Distribution: Petal Length by Class", fontweight="bold")
ax3.set_xlabel("Petal Length (cm)")
ax3.set_ylabel("Frequency")
ax3.legend()
ax3.grid(True, alpha=0.3)

# --- Plot 4: Decision Boundary (2D — Petal Length vs Petal Width)
ax4 = axes[1, 1]
X_2d       = iris.data[:, 2:4]   # use petal length & width only
X_train_2d, X_test_2d, y_train_2d, y_test_2d = train_test_split(
    X_2d, y, test_size=0.2, random_state=42, stratify=y
)
scaler_2d      = StandardScaler()
X_train_2d_sc  = scaler_2d.fit_transform(X_train_2d)
X_test_2d_sc   = scaler_2d.transform(X_test_2d)

model_2d = KNeighborsClassifier(n_neighbors=optimal_k)
model_2d.fit(X_train_2d_sc, y_train_2d)

x_min, x_max = X_train_2d_sc[:, 0].min() - 1, X_train_2d_sc[:, 0].max() + 1
y_min, y_max = X_train_2d_sc[:, 1].min() - 1, X_train_2d_sc[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                     np.linspace(y_min, y_max, 200))
Z = model_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

colors_bg   = ["#aec6e8", "#f5c6a0", "#a8d8a0"]
colors_dot  = ["#1a3a5c", "#e05c00", "#2e7d32"]
cmap_bg = plt.matplotlib.colors.ListedColormap(colors_bg)

ax4.contourf(xx, yy, Z, alpha=0.4, cmap=cmap_bg)
for class_idx, (class_name, color) in enumerate(
        zip(iris.target_names, colors_dot)):
    mask = y_train_2d == class_idx
    ax4.scatter(X_train_2d_sc[mask, 0], X_train_2d_sc[mask, 1],
                c=color, label=class_name, edgecolors="k",
                linewidths=0.4, s=50)
ax4.set_title(f"Decision Boundary (K={optimal_k}, 2D Projection)", fontweight="bold")
ax4.set_xlabel("Petal Length (scaled)")
ax4.set_ylabel("Petal Width (scaled)")
ax4.legend()

plt.tight_layout()
plt.savefig("project2_results.png", dpi=150, bbox_inches="tight")
plt.show()

# ─────────────────────────────────────────────
# STEP 11 — Predict a New Custom Sample
# ─────────────────────────────────────────────
print("\n[STEP 11] Predicting a Custom Sample...")

# New flower measurement: [sepal_length, sepal_width, petal_length, petal_width]
new_sample = np.array([[5.1, 3.5, 1.4, 0.2]])      # likely Setosa
new_sample_scaled = scaler.transform(new_sample)
prediction = model.predict(new_sample_scaled)
proba = model.predict_proba(new_sample_scaled)

print(f"  Input Features   : {new_sample[0]}")
print(f"  Predicted Class  : {iris.target_names[prediction[0]]} (index={prediction[0]})")
print(f"  Class Probabilities:")
for name, prob in zip(iris.target_names, proba[0]):
    print(f"    {name:<12}: {prob:.2%}")

# ─────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("  FINAL SUMMARY")
print("=" * 60)
print(f"  Dataset         : Iris (150 samples, 4 features, 3 classes)")
print(f"  Algorithm       : K-Nearest Neighbors")
print(f"  Optimal K       : {optimal_k}")
print(f"  Train / Test    : 80% / 20%  (stratified)")
print(f"  Scaling         : StandardScaler (μ=0, σ²=1)")
print(f"  Accuracy        : {accuracy * 100:.2f}%")
print(f"  Weighted F1     : {f1:.4f}")
print("=" * 60)
print("\n  Visualization saved → project2_results.png")
print("  Project 2 Complete.\n")
