import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model_v2.joblib"

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

from preprocessing_v2 import CLASSES, FEATURE_NAMES


# =========================
# 1. CHARGER LE DATASET V2
# =========================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "banana_features_v2.csv"

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset introuvable : {DATA_PATH}\n"
        "Execute d'abord preprocessing_v2.py"
    )

df = pd.read_csv(DATA_PATH)

print("Dimensions :", df.shape)

print("\nApercu du dataset V2 :")
print(df.head())

print("\nInformations :")
df.info()

print("\nValeurs manquantes :")
print(df.isnull().sum())


# =========================
# 2. VERIFICATION DES DONNEES
# =========================

required_columns = FEATURE_NAMES + ["target"]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Colonnes manquantes : {missing_columns}"
    )

if df[required_columns].isnull().any().any():
    raise ValueError(
        "Le dataset contient des valeurs manquantes."
    )

if not np.isfinite(
    df[FEATURE_NAMES].to_numpy()
).all():
    raise ValueError(
        "Le dataset contient des valeurs infinies."
    )

print("\nRepartition des classes :")
print(df["target"].value_counts())


# =========================
# 3. DEFINIR X ET y
# =========================

X = df[FEATURE_NAMES]
y = df["target"]

print("\nDimensions de X :", X.shape)
print("Dimensions de y :", y.shape)

print("\nClasses disponibles :")
print(y.unique())


# =========================
# 4. TRAIN / TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTrain :", X_train.shape)
print("Test :", X_test.shape)

print("\nRepartition du train :")
print(y_train.value_counts())

print("\nRepartition du test :")
print(y_test.value_counts())


# =========================
# 5. CREER LES MODELES
# =========================

models = {

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        (
            "model",
            LogisticRegression(max_iter=1000)
        )
    ]),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
}


# =========================
# 6. VALIDATION CROISEE
# =========================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = {}

for name, model in models.items():

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="f1_macro",
        n_jobs=1,
        error_score="raise"
    )

    results[name] = {
        "model": model,
        "mean_f1": scores.mean(),
        "std_f1": scores.std()
    }

    print(f"\n{name}")
    print("F1 par division :", scores)
    print("F1 moyen :", scores.mean())
    print("Ecart-type :", scores.std())


# =========================
# 7. COMPARAISON DES MODELES
# =========================

comparison = pd.DataFrame({

    name: {
        "F1_mean": result["mean_f1"],
        "F1_std": result["std_f1"]
    }

    for name, result in results.items()

}).T

comparison = comparison.sort_values(
    by="F1_mean",
    ascending=False
)

print("\nComparaison des modeles V2 :")
print(comparison)

comparison.to_csv(
    BASE_DIR / "model_comparison_v2.csv"
)


# =========================
# 8. SELECTION DU MEILLEUR MODELE
# =========================

best_name = comparison.index[0]

best_model = results[best_name]["model"]

print("\nMeilleur modele V2 :", best_name)

best_model.fit(X_train, y_train)


# =========================
# 9. EVALUATION DU TEST
# =========================

y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

print("\n======================")
print("RESULTATS FINAUX V2")
print("======================")

print("Accuracy :", accuracy)
print("Precision macro :", precision)
print("Recall macro :", recall)
print("F1-score macro :", f1)

report = classification_report(
    y_test,
    y_pred,
    labels=CLASSES,
    zero_division=0
)

print("\nClassification report :")
print(report)


# =========================
# 10. SAUVEGARDE DES METRIQUES
# =========================

metrics = pd.DataFrame([{
    "version": "V2",
    "best_model": best_name,
    "cv_f1_mean": results[best_name]["mean_f1"],
    "cv_f1_std": results[best_name]["std_f1"],
    "accuracy": accuracy,
    "precision_macro": precision,
    "recall_macro": recall,
    "f1_macro": f1
}])

metrics_path = BASE_DIR / "metrics_v2.csv"

metrics.to_csv(
    metrics_path,
    index=False
)

print(f"\nMetriques sauvegardees : {metrics_path}")


# =========================
# 11. MATRICE DE CONFUSION
# =========================

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    labels=CLASSES,
    cmap="Blues",
    values_format="d"
)

plt.title(
    f"FreshGuard AI V2 - {best_name}"
)

plt.tight_layout()

plt.savefig(
    BASE_DIR / "confusion_matrix_v2.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# =========================
# 12. IMPORTANCE DES FEATURES
# =========================

if hasattr(best_model, "feature_importances_"):

    importance = pd.Series(
        best_model.feature_importances_,
        index=X.columns
    )

    importance = importance.sort_values(
        ascending=False
    )

    print("\nFeature Importance V2 :")
    print(importance)

    importance.plot(
        kind="barh",
        figsize=(8, 5),
        title="Feature Importance - V2"
    )

    plt.tight_layout()

    plt.savefig(
        BASE_DIR / "feature_importance_v2.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.show()

elif best_name == "Logistic Regression":

    coefficients = best_model.named_steps[
        "model"
    ].coef_

    importance = pd.Series(
        np.mean(np.abs(coefficients), axis=0),
        index=X.columns
    ).sort_values(ascending=False)

    print("\nMagnitude moyenne des coefficients :")
    print(importance)

    importance.plot(
        kind="barh",
        figsize=(8, 5),
        title="Coefficient Magnitude - V2"
    )

    plt.tight_layout()

    plt.savefig(
        BASE_DIR / "feature_importance_v2.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.show()


# =========================
# 13. EXPORTER LE MODELE V2
# =========================

model_path = BASE_DIR / "model_v2.joblib"

joblib.dump(best_model, model_path)

print(f"\nModele V2 sauvegarde : {model_path}")