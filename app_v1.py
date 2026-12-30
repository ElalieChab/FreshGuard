import gradio as gr

from predict_v1 import (
    load_model,
    predict_image,
    CLASS_NAMES
)


# charger le modele une seule fois

model = load_model()


# fonction appelee par Gradio

def analyse_banana(image_path):

    prediction, probabilities = predict_image(
        model,
        image_path
    )

    confidence = max(probabilities)

    interpretation = CLASS_NAMES[prediction]


    scores = {
        CLASS_NAMES[label]: float(probability)
        for label, probability in zip(
            model.classes_,
            probabilities
        )
    }

    return interpretation, confidence, scores


# construire l'interface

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
            label="Confiance du modele"
        ),

        gr.Label(
            label="Probabilites par classe"
        )

    ],

    title="FreshGuard AI",

    description=(
        "Intelligence artificielle pour "
        "detecter la maturite des bananes"
    )

)


# lancer l'application
if __name__ == "__main__":

    interface.launch()