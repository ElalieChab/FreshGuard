import joblib
import pandas as pd
import numpy as np

from pathlib import Path

from preprocessing_v2 import (
    load_image,
    extract_features,
    FEATURE_NAMES
)


# =========================
# 1. CONFIGURATION
# =========================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model_v2.joblib"

IMAGE_PATH = (
    BASE_DIR
    / "test_images"
    / "banana_rotten.png"
)

CLASS_NAMES = {
    "unripe": "Banane non mure",
    "ripe": "Banane mure",
    "rotten": "Banane pourrie"
}

from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model_v2.joblib"

# =========================
# 2. CHARGER LE MODELE V2
# =========================

def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Modele introuvable : {MODEL_PATH}\n"
            "Execute d'abord train_v2.py"
        )

    model = joblib.load(MODEL_PATH)

    print(f"Modele charge : {MODEL_PATH}")
    print(f"Type : {type(model).__name__}")

    return model


# =========================
# 3. PREPARER L'IMAGE
# =========================

def prepare_image(image_path):

    image_path = Path(image_path)

    if not image_path.is_file():

        raise FileNotFoundError(
            f"Image introuvable : {image_path}"
        )

    image = load_image(image_path)

    if image is None:

        raise ValueError(
            f"Impossible de lire l'image : "
            f"{image_path}"
        )

    # Extraction V2 :
    # segmentation + RGB + HSV
    features = extract_features(image)

    # Verification du nombre de features
    if len(features) != len(FEATURE_NAMES):

        raise ValueError(
            f"Nombre de features incorrect : "
            f"{len(features)} au lieu de "
            f"{len(FEATURE_NAMES)}"
        )

    X_new = pd.DataFrame(
        [features],
        columns=FEATURE_NAMES
    )

    # Verification des valeurs numeriques
    if not np.isfinite(
        X_new.to_numpy()
    ).all():

        raise ValueError(
            "Les features contiennent "
            "des valeurs invalides."
        )

    return X_new


# =========================
# 4. PREDICTION
# =========================

def predict_image(model, image_path):

    X_new = prepare_image(image_path)

    print("\nFeatures extraites :")

    print(X_new.to_string(index=False))

    print("\nDimensions des donnees :")

    print(X_new.shape)

    # Verification de compatibilite
    if hasattr(model, "feature_names_in_"):

        if list(model.feature_names_in_) != list(
            X_new.columns
        ):

            raise ValueError(
                "Les variables ne correspondent "
                "pas a celles du modele."
            )

    # Classe predite
    prediction = model.predict(X_new)[0]

    # Probabilites
    probabilities = model.predict_proba(
        X_new
    )[0]

    return prediction, probabilities


# =========================
# 5. AFFICHER LES RESULTATS
# =========================

def display_results(
        model,
        prediction,
        probabilities
):

    print("\n" + "=" * 40)

    print("RESULTAT FRESHGUARD AI V2")

    print("=" * 40)

    print(f"Classe : {prediction}")

    print(
        f"Interpretation : "
        f"{CLASS_NAMES.get(prediction, prediction)}"
    )

    confidence = np.max(probabilities)

    print(
        f"Score de confiance du modele : "
        f"{confidence:.2%}"
    )

    print("\nProbabilites par classe :")

    for label, probability in zip(
            model.classes_,
            probabilities
    ):

        print(
            f"{label:<10} : "
            f"{probability:.2%}"
        )


# =========================
# 6. EXECUTION
# =========================

if __name__ == "__main__":

    model = load_model()

    prediction, probabilities = predict_image(
        model,
        IMAGE_PATH
    )

    display_results(
        model,
        prediction,
        probabilities
    )