from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File

from predict_v1 import load_model



@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Demarrage de FreshGuard AI...")

    app.state.model = load_model()

    print("Modele pret pour les predictions !")

    yield

    print("Arret de FreshGuard AI")


# Creation de l'API

app = FastAPI(
    title="FreshGuard AI",
    description="API de prediction de maturite des bananes",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
def home():
    return {
        "message": "Bienvenue sur FreshGuard AI",
        "status": "API active"
    }



@app.post("/predict")
def predict(file: UploadFile = File(...)):

    return {
        "message": "Image recue avec succes",
        "filename": file.filename,
        "content_type": file.content_type
    }