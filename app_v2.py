import gradio as gr

from predict_v2 import (
    load_model,
    predict_image,
    CLASS_NAMES
)


# =========================
# 1. CHARGER LE MODELE V2
# =========================

# Charger le modele une seule fois

model = load_model()


# =========================
# 2. FONCTION D'ANALYSE
# =========================

def analyse_banana(image_path):

    if image_path is None:

        raise gr.Error(
            "Veuillez importer une image."
        )

    try:

        prediction, probabilities = predict_image(
            model,
            image_path
        )

    except (ValueError, FileNotFoundError) as e:

        raise gr.Error(str(e))

    confidence = float(max(probabilities))

    interpretation = CLASS_NAMES.get(
        prediction,
        prediction
    )

    scores = {
        CLASS_NAMES.get(label, label): float(probability)
        for label, probability in zip(
            model.classes_,
            probabilities
        )
    }

    return interpretation, confidence, scores


# =========================
# 3. INTERFACE GRADIO
# =========================

interface = gr.Interface(

    fn=analyse_banana,

    inputs=gr.Image(

        type="filepath",

        label="Importer une image de banane"
    ),

    outputs=[

        gr.Textbox(

            label="Etat de la banane"
        ),

        gr.Number(

            label="Confiance du modele",
            precision=4
        ),

        gr.Label(

            label="Probabilites par classe",
            num_top_classes=3
        )

    ],

    title="🍌 FreshGuard AI V2",

    description=(

        "Intelligence artificielle pour "
        "detecter la maturite des bananes "
        "a partir de la segmentation "
        "et de l'analyse des couleurs RGB et HSV."
    ),

    flagging_mode="never"
)


# =========================
# 4. LANCER L'APPLICATION
# =========================

if __name__ == "__main__":

    interface.launch()