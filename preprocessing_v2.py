import cv2
import numpy as np
import pandas as pd

from pathlib import Path


# =========================
# CONFIGURATION
# =========================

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


# =========================
# 1. CHARGEMENT DE L'IMAGE
# =========================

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


# =========================
# 2. SEGMENTATION GRABCUT
# =========================

def segment_banana(image):

    height, width = image.shape[:2]

    # Masque initial
    mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    # Modeles internes de GrabCut
    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)

    # Rectangle initial autour de l'objet
    margin = 10

    rect = (
        margin,
        margin,
        width - 2 * margin,
        height - 2 * margin
    )

    # GrabCut travaille ici en BGR
    image_bgr = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR
    )

    cv2.grabCut(
        image_bgr,
        mask,
        rect,
        bg_model,
        fg_model,
        5,
        cv2.GC_INIT_WITH_RECT
    )

    # 1 et 3 correspondent aux pixels
    # consideres comme appartenant a l'objet
    binary_mask = np.where(
        (mask == cv2.GC_FGD) |
        (mask == cv2.GC_PR_FGD),
        1,
        0
    ).astype(np.uint8)

    return binary_mask

def segment_banana_hsv(image):

    # Conversion RGB vers HSV
    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2HSV
    )

    # Extraction de la saturation
    saturation = hsv[:, :, 1]

    # Seuil initial a tester
    mask = np.where(
        saturation > 35,
        255,
        0
    ).astype(np.uint8)

    # Nettoyage du masque
    kernel = np.ones(
        (3, 3),
        np.uint8
    )

    # Suppression des petits points
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    # Fermeture des petits trous
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    # Recherche des composantes connexes
    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8
        )
    )

    # Aucune composante autre que le fond
    if num_labels <= 1:
        return np.zeros_like(mask)

    # Conservation de la plus grande composante
    largest_label = (
        1 + np.argmax(
            stats[1:, cv2.CC_STAT_AREA]
        )
    )

    mask = np.where(
        labels == largest_label,
        1,
        0
    ).astype(np.uint8)

    mask = fill_mask_holes(mask)

    return mask

def fill_mask_holes(mask):

    # Conversion vers un masque 0-255
    mask = (mask * 255).astype(np.uint8)

    # Copie du masque
    flood = mask.copy()

    height, width = mask.shape

    # Masque interne necessaire a floodFill
    flood_mask = np.zeros(
        (height + 2, width + 2),
        np.uint8
    )

    # Remplissage du fond depuis le coin
    cv2.floodFill(
        flood,
        flood_mask,
        (0, 0),
        255
    )

    # Inversion
    flood_inv = cv2.bitwise_not(flood)

    # Remplissage des trous internes
    filled = mask | flood_inv

    return (filled > 0).astype(np.uint8)

# =========================
# 3. FEATURE ENGINEERING V2
# =========================

def extract_features(image):

    features = []

    # Segmentation de la banane
    mask = segment_banana(image)

    # Pixels appartenant a la banane
    pixels = mask == 1

    if not np.any(pixels):
        raise ValueError(
            "Segmentation vide."
        )

    # Caracteristiques RGB
    for channel in range(3):

        values = image[:, :, channel][pixels]

        mean = np.mean(values)
        std = np.std(values)

        features.append(mean)
        features.append(std)

    # Conversion RGB vers HSV
    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2HSV
    )

    # Caracteristiques HSV
    for channel in range(3):

        values = hsv[:, :, channel][pixels]

        mean = np.mean(values)
        std = np.std(values)

        features.append(mean)
        features.append(std)

    return features


# =========================
# 4. PARCOURS DU DATASET
# =========================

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

            try:

                features = extract_features(image)

            except (ValueError, cv2.error) as error:

                print(
                    f"Segmentation impossible : "
                    f"{image_path.name} - {error}"
                )

                continue

            features.append(label)

            data.append(features)

    return data


# =========================
# 5. SAUVEGARDE DU DATASET
# =========================

def save_dataset(data):

    columns = FEATURE_NAMES + ["target"]

    if not data:

        raise ValueError("Aucune image exploitable.")

    df = pd.DataFrame(
        data,
        columns=columns
    )

    # Nouveau fichier pour ne pas ecraser la V1
    output_path = BASE_DIR / "banana_features_v2.csv"

    df.to_csv(output_path, index=False)

    print("\nApercu du dataset V2 :")

    print(df.head())

    print("\nDimensions :", df.shape)

    print("\nRepartition des classes :")

    print(df["target"].value_counts())

    print(f"\nDataset sauvegarde : {output_path}")

    return df

def get_mask_ratio(mask):

    return np.mean(mask > 0) * 100



# =========================
# 6. EXECUTION
# =========================

if __name__ == "__main__":

    data = create_dataset()

    df = save_dataset(data)