import joblib
import pandas as pd

from pathlib import Path

from preprocessing_v1 import (load_image, extract_features, FEATURE_NAMES)


# config

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model.joblib"

IMAGE_PATH = BASE_DIR / "test_images" / "banana_rotten.png"

CLASS_NAMES = {
    "unripe": "Banane non mure",
    "ripe": "Banane mure",
    "rotten": "Banane pourrie"
}


# charger le modele

def load_model():

    if not MODEL_PATH.is_file():

        raise FileNotFoundError(
            f"Modele introuvable : {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    print(
        f"Modele charge : {MODEL_PATH.name}"
    )

    print(
        f"Type du modele : "
        f"{type(model).__name__}"
    )

    return model


# preparer l'image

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

    features = extract_features(image)

    X_new = pd.DataFrame(
        [features],
        columns=FEATURE_NAMES
    )

    return X_new


# prediction

def predict_image(model, image_path):

    X_new = prepare_image(image_path)

    print("\nDimensions des donnees :")

    print(X_new.shape)


    if hasattr(model, "feature_names_in_"):

        if list(model.feature_names_in_) != list(
            X_new.columns
        ):

            raise ValueError(
                "Les variables ne correspondent "
                "pas a celles du modele."
            )

    prediction = model.predict(X_new)[0]

    probabilities = model.predict_proba(
        X_new
    )[0]

    return prediction, probabilities


# afficher les resultats

def display_results(
        model,
        prediction,
        probabilities
):

    print("\nRESULTAT DE LA PREDICTION")

    print("-" * 40)

    print(f"Classe : {prediction}")

    print(
        f"Interpretation : "
        f"{CLASS_NAMES[prediction]}"
    )

    confidence = max(probabilities)

    print(
        f"Confiance du modele : "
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


# execution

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