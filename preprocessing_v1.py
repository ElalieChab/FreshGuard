import cv2
import numpy as np
import pandas as pd

from pathlib import Path


# config

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"

CLASSES = ["unripe", "ripe", "rotten"]

IMAGE_SIZE = (128, 128)

FEATURE_NAMES = [
    "mean_R", "std_R",
    "mean_G", "std_G",
    "mean_B", "std_B",
    "mean_H", "std_H",
    "mean_S", "std_S",
    "mean_V", "std_V"
]


# chargement d`une image

def load_image(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        return None

    image = cv2.resize(image, IMAGE_SIZE)

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    return image


# feature engineering

def extract_features(image):

    features = []

    # Caracteristiques RGB
    for channel in range(3):

        mean = np.mean(image[:, :, channel])
        std = np.std(image[:, :, channel])

        features.append(mean)
        features.append(std)

    # Conversion du RGB vers HSV
    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2HSV
    )

    # Caracteristiques HSV
    for channel in range(3):

        mean = np.mean(hsv[:, :, channel])
        std = np.std(hsv[:, :, channel])

        features.append(mean)
        features.append(std)

    return features


# parcours du dataset

def create_dataset():

    data = []

    for label in CLASSES:

        class_path = DATA_DIR / label

        if not class_path.is_dir():
            raise FileNotFoundError(
                f"Dossier introuvable : {class_path}"
            )

        print(f"Traitement de la classe : {label}")

        for image_path in class_path.iterdir():

            if image_path.suffix.lower() not in [
                ".jpg", ".jpeg", ".png", ".webp"
            ]:
                continue

            image = load_image(image_path)

            if image is None:
                print(
                    f"Image ignoree : {image_path.name}"
                )
                continue

            features = extract_features(image)

            features.append(label)

            data.append(features)

    return data


# creation du df

def save_dataset(data):

    columns = FEATURE_NAMES + ["target"]

    if not data:
        raise ValueError("Aucune image exploitable.")

    df = pd.DataFrame(data, columns=columns)

    output_path = BASE_DIR / "banana_features.csv"

    df.to_csv(output_path, index=False)

    print("\nApercu du dataset :")

    print(df.head())

    print("\nDimensions :", df.shape)

    print("\nRepartition des classes :")

    print(df["target"].value_counts())

    print(f"\nDataset sauvegarde : {output_path}")

    return df


# execution

if __name__ == "__main__":

    data = create_dataset()

    df = save_dataset(data)