from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# Allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load your trained model
model = joblib.load("model2.pkl")

# Define what kind of data the API expects
class InputData(BaseModel):
    features: list

@app.post("/predict")
def predict(data: InputData):
    try:
        # Convert input safely
        X = np.array(data.features, dtype=float).reshape(1, -1)

        # Run model prediction
        prediction = model.predict(X)[0]

        # Optional probability (if model supports it)
        prob = None
        if hasattr(model, "predict_proba"):
            try:
                prob = float(model.predict_proba(X)[0][1])
            except Exception as e:
                print("Warning: could not compute probability:", e)

        return {"prediction": int(prediction), "probability": prob}

    except Exception as e:
        print("ERROR in /predict:", e)
        return {"error": str(e)}
