
# ============================================================
# PROJECT 01: CUSTOMER CHURN INTELLIGENCE SYSTEM
# Dataset: IBM Telco Customer Churn Benchmark
# Models: Logistic Regression and Random Forest
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from sklearn.inspection import permutation_importance


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "Telco-Customer-Churn.csv"

REPORT_DIR = BASE_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATASET
# ============================================================

df = pd.read_csv(DATA_PATH)

# Preserve customer IDs for exported predictions
customer_ids = df["customerID"].copy()

print("\n========== CUSTOMER CHURN DATASET ==========")
print("Total customers:", len(df))
print("Total columns:", len(df.columns))


# ============================================================
# 3. DATA CLEANING
# ============================================================

df = df.drop(columns=["customerID"])

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

X = df.drop(columns=["Churn"])
y = df["Churn"]

print("\n========== DATA CLEANING ==========")
print("Customer records:", len(df))
print("Missing TotalCharges:", X["TotalCharges"].isna().sum())
print("Churned customers:", int(y.sum()))
print("Retained customers:", int((y == 0).sum()))


# ============================================================
# 4. IDENTIFY FEATURES
# ============================================================

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=["number"]
).columns.tolist()

print("\n========== FEATURE INFORMATION ==========")
print("Numerical features:", len(numerical_features))
print("Categorical features:", len(categorical_features))
print("Total input features:", X.shape[1])


# ============================================================
# 5. TRAINING, VALIDATION AND TESTING SPLIT
# ============================================================

X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.25,
    random_state=42,
    stratify=y_temp
)

print("\n========== DATA SPLIT ==========")
print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

print("\nThree-way data split completed!")


# ============================================================
# 6. PREPROCESSING FUNCTION
# ============================================================

def create_preprocessor():

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])


# ============================================================
# 7. BUILD MACHINE LEARNING MODELS
# ============================================================

logistic_model = Pipeline([
    ("preprocessor", create_preprocessor()),
    ("classifier", LogisticRegression(max_iter=3000))
])

rf_model = Pipeline([
    ("preprocessor", create_preprocessor()),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ))
])


# ============================================================
# 8. TRAIN BOTH MODELS
# ============================================================

print("\n========== MODEL TRAINING ==========")

logistic_model.fit(X_train, y_train)
print("Logistic Regression trained successfully!")

rf_model.fit(X_train, y_train)
print("Random Forest trained successfully!")


# ============================================================
# 9. VALIDATION-BASED THRESHOLD SELECTION
# ============================================================

def select_best_threshold(model, X_validation, y_validation, model_name):

    probabilities = model.predict_proba(X_validation)[:, 1]

    thresholds = [0.30, 0.35, 0.40, 0.45, 0.50]

    best_threshold = 0.50
    best_f1 = -1

    print(
        f"\n========== {model_name} "
        "VALIDATION THRESHOLD ANALYSIS =========="
    )

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        precision = precision_score(
            y_validation, predictions, zero_division=0
        )

        recall = recall_score(
            y_validation, predictions, zero_division=0
        )

        f1 = f1_score(
            y_validation, predictions, zero_division=0
        )

        print(
            f"Threshold: {threshold:.2f} | "
            f"Precision: {precision:.2%} | "
            f"Recall: {recall:.2%} | "
            f"F1: {f1:.2%}"
        )

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold

    print("Selected threshold:", best_threshold)
    print("Validation F1:", f"{best_f1:.2%}")

    return best_threshold, best_f1


logistic_threshold, logistic_val_f1 = select_best_threshold(
    logistic_model, X_val, y_val, "LOGISTIC REGRESSION"
)

rf_threshold, rf_val_f1 = select_best_threshold(
    rf_model, X_val, y_val, "RANDOM FOREST"
)


# ============================================================
# 10. SELECT MODEL USING VALIDATION PERFORMANCE
# ============================================================

if logistic_val_f1 >= rf_val_f1:

    best_model = logistic_model
    best_model_name = "LOGISTIC REGRESSION"
    best_threshold = logistic_threshold

else:

    best_model = rf_model
    best_model_name = "RANDOM FOREST"
    best_threshold = rf_threshold

print("\n========== MODEL SELECTION ==========")
print("Selected model:", best_model_name)
print("Selected threshold:", best_threshold)


# ============================================================
# 11. FINAL TEST EVALUATION
# ============================================================

def evaluate_model(model, threshold, model_name):

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (probabilities >= threshold).astype(int)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    roc_auc = roc_auc_score(y_test, probabilities)

    matrix = confusion_matrix(y_test, predictions)

    print(f"\n========== {model_name} TEST PERFORMANCE ==========")

    print(f"Selected threshold: {threshold:.2f}")
    print(f"Accuracy:  {accuracy:.2%}")
    print(f"Precision: {precision:.2%}")
    print(f"Recall:    {recall:.2%}")
    print(f"F1 Score:  {f1:.2%}")
    print(f"ROC-AUC:   {roc_auc:.4f}")

    print("\nConfusion Matrix:")
    print(matrix)

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Retained", "Churned"],
        zero_division=0
    ))

    return {
        "Model": model_name,
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc,
        "Predictions": predictions,
        "Probabilities": probabilities,
        "Confusion Matrix": matrix
    }


logistic_results = evaluate_model(
    logistic_model,
    logistic_threshold,
    "LOGISTIC REGRESSION"
)

rf_results = evaluate_model(
    rf_model,
    rf_threshold,
    "RANDOM FOREST"
)


# ============================================================
# 12. MODEL COMPARISON AND EXPORT
# ============================================================

comparison = pd.DataFrame([
    {k: v for k, v in logistic_results.items()
     if k in ["Model", "Threshold", "Accuracy",
              "Precision", "Recall", "F1 Score", "ROC-AUC"]},

    {k: v for k, v in rf_results.items()
     if k in ["Model", "Threshold", "Accuracy",
              "Precision", "Recall", "F1 Score", "ROC-AUC"]}
])

print("\n========== FINAL MODEL COMPARISON ==========")
print(comparison.set_index("Model").round(4).to_string())

comparison.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)


# ============================================================
# 13. MODEL PERFORMANCE CHART
# ============================================================

metrics_to_plot = [
    "Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"
]

comparison.set_index("Model")[metrics_to_plot].plot(
    kind="bar",
    figsize=(11, 6)
)

plt.title("Machine Learning Model Performance Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "model_performance_comparison.png",
    dpi=300
)

plt.close()


# ============================================================
# 14. CONFUSION MATRIX VISUALIZATION
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, result in zip(
    axes,
    [logistic_results, rf_results]
):

    matrix = result["Confusion Matrix"]

    ax.imshow(matrix, cmap="Blues")

    ax.set_title(result["Model"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Retained", "Churned"])
    ax.set_yticklabels(["Retained", "Churned"])

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(matrix[i, j]),
                ha="center",
                va="center",
                color="black"
            )

plt.suptitle("Confusion Matrix Comparison")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "confusion_matrix_comparison.png",
    dpi=300
)

plt.close()


# ============================================================
# 15. FEATURE IMPORTANCE ANALYSIS
# ============================================================

print("\n========== FEATURE IMPORTANCE ANALYSIS ==========")

importance_result = permutation_importance(
    best_model,
    X_val,
    y_val,
    scoring="roc_auc",
    n_repeats=5,
    random_state=42,
    n_jobs=-1
)

feature_importance = pd.DataFrame({
    "Feature": X_val.columns,
    "Importance": importance_result.importances_mean,
    "Standard Deviation": importance_result.importances_std
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Important Features:")

print(
    feature_importance.head(10).round(4).to_string(index=False)
)

feature_importance.to_csv(
    REPORT_DIR / "feature_importance.csv",
    index=False
)


# Feature importance chart

top_features = feature_importance.head(10).sort_values(
    by="Importance"
)

plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"],
    top_features["Importance"],
    xerr=top_features["Standard Deviation"]
)

plt.title(
    f"Top 10 Churn Factors - {best_model_name}"
)

plt.xlabel("Permutation Importance (ROC-AUC decrease)")
plt.ylabel("Customer Features")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "top_churn_factors.png",
    dpi=300
)

plt.close()


# ============================================================
# 16. TEST DATA CUSTOMER PREDICTIONS
# ============================================================

test_probabilities = best_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

test_output = pd.DataFrame({
    "CustomerID": customer_ids.loc[X_test.index],
    "Actual Churn": y_test.map({0: "No", 1: "Yes"}),
    "Predicted Churn": pd.Series(
        test_predictions, index=X_test.index
    ).map({0: "No", 1: "Yes"}),
    "Churn Probability": test_probabilities,
    "Model": best_model_name
})

test_output.to_csv(
    REPORT_DIR / "test_predictions.csv",
    index=False
)


# ============================================================
# 17. FULL DATASET CUSTOMER RISK CATEGORISATION
# ============================================================

all_probabilities = best_model.predict_proba(X)[:, 1]

# Risk categories are operational screening bands.
# High: at least 0.20 above the selected decision threshold.
# Medium: at or above the selected decision threshold.
# Low: below the selected decision threshold.

high_risk_cutoff = min(best_threshold + 0.20, 1.0)

risk_categories = []

for probability in all_probabilities:

    if probability >= high_risk_cutoff:
        risk_categories.append("High")

    elif probability >= best_threshold:
        risk_categories.append("Medium")

    else:
        risk_categories.append("Low")


risk_output = pd.DataFrame({
    "CustomerID": customer_ids,
    "Churn Probability": all_probabilities,
    "Risk Category": risk_categories,
    "Predicted Churn": [
        "Yes" if p >= best_threshold else "No"
        for p in all_probabilities
    ],
    "Model Used": best_model_name
})

risk_output = risk_output.sort_values(
    by="Churn Probability",
    ascending=False
)

risk_output.to_csv(
    REPORT_DIR / "customer_risk_predictions.csv",
    index=False
)

print("\n========== CUSTOMER RISK DISTRIBUTION ==========")

print(
    risk_output["Risk Category"].value_counts()
)


# ============================================================
# 18. CUSTOMER RISK DISTRIBUTION CHART
# ============================================================

risk_counts = risk_output["Risk Category"].value_counts().reindex(
    ["High", "Medium", "Low"],
    fill_value=0
)

plt.figure(figsize=(8, 5))

plt.bar(
    risk_counts.index,
    risk_counts.values
)

plt.title("Customer Churn Risk Distribution")
plt.xlabel("Risk Category")
plt.ylabel("Number of Customers")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "customer_risk_distribution.png",
    dpi=300
)

plt.close()


# ============================================================
# 19. BUSINESS SUMMARY
# ============================================================

high_risk_customers = int(
    (risk_output["Risk Category"] == "High").sum()
)

medium_risk_customers = int(
    (risk_output["Risk Category"] == "Medium").sum()
)

low_risk_customers = int(
    (risk_output["Risk Category"] == "Low").sum()
)

print("\n========== BUSINESS INSIGHTS ==========")

print("Selected model:", best_model_name)
print("Decision threshold:", best_threshold)

print("High-risk customers:", high_risk_customers)
print("Medium-risk customers:", medium_risk_customers)
print("Low-risk customers:", low_risk_customers)

print("\nTop 5 churn-associated features:")

for feature in feature_importance.head(5)["Feature"]:
    print("-", feature)


# ============================================================
# 20. PROJECT OUTPUTS
# ============================================================

print("\n========== GENERATED PROJECT FILES ==========")

print("Reports folder:", REPORT_DIR)
print("Figures folder:", FIGURE_DIR)

print("\nGenerated reports:")
print("- model_comparison.csv")
print("- feature_importance.csv")
print("- test_predictions.csv")
print("- customer_risk_predictions.csv")

print("\nGenerated charts:")
print("- model_performance_comparison.png")
print("- confusion_matrix_comparison.png")
print("- top_churn_factors.png")
print("- customer_risk_distribution.png")

print("\n========== PROJECT EXECUTION COMPLETED ==========")
