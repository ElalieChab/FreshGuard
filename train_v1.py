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

from preprocessing import CLASSES


# charger le dataset

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "banana_features.csv"

df = pd.read_csv(DATA_PATH)

print("Dimensions :", df.shape)

print("\nApercu du dataset :")

print(df.head())

print("\nInformations :")

print(df.info())


# definir x et y

X = df.drop(columns=["target"])

y = df["target"]

print("Dimensions de X :", X.shape)

print("Dimensions de y :", y.shape)

print("\nClasses disponibles :")

print(y.unique())


# train test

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


# creer les modeles

models = {

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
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


# validation croisee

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
        n_jobs=1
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


# comparaison des modele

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

print("\nComparaison des modeles :")

print(comparison)


# selectionner le meilleur des models

best_name = comparison.index[0]

best_model = results[best_name]["model"]

print("\nMeilleur modele :", best_name)

best_model.fit(X_train, y_train)


# evaluation du test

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

print("\nRESULTATS FINAUX")

print("Accuracy :", accuracy)

print("Precision :", precision)

print("Recall :", recall)

print("F1-score :", f1)

print("\nClassification report :")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# matrice de confusion

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    labels=CLASSES,
    cmap="Blues",
    values_format="d"
)

plt.title(f"Confusion Matrix - {best_name}")

plt.tight_layout()

plt.savefig(
    BASE_DIR / "confusion_matrix.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# feature imprtance

if hasattr(best_model, "feature_importances_"):

    importance = pd.Series(
        best_model.feature_importances_,
        index=X.columns
    )

    importance = importance.sort_values(
        ascending=False
    )

    print("\nFeature Importance :")

    print(importance)

    importance.plot(
        kind="barh",
        figsize=(8, 5),
        title="Feature Importance"
    )

    plt.tight_layout()

    plt.savefig(
        BASE_DIR / "feature_importance.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.show()


# exporter le modele

model_path = BASE_DIR / "model.joblib"

joblib.dump(best_model, model_path)

print(f"\nModele sauvegarde : {model_path}")