from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np

# load model & data
pipe = pickle.load(open('pipe.pkl', 'rb'))
df = pickle.load(open('df.pkl', 'rb'))

app = FastAPI(title="Laptop Price Predictor API")

# -----------------------------
# Input schema
# -----------------------------
class LaptopInput(BaseModel):
    company: str
    type: str
    ram: int
    weight: float
    touchscreen: int
    ips: int
    screen_size: float
    resolution: str
    cpu: str
    hdd: int
    ssd: int
    gpu: str
    os: str

# -----------------------------
# Home route
# -----------------------------
@app.get("/")
def home():
    return {"message": "Laptop Price Predictor API is running"}

# -----------------------------
# Prediction route
# -----------------------------
@app.post("/predict")
def predict(data: LaptopInput):

    X_res = int(data.resolution.split('x')[0])
    Y_res = int(data.resolution.split('x')[1])

    ppi = ((X_res**2 + Y_res**2) ** 0.5) / data.screen_size

    query = np.array([
        data.company,
        data.type,
        data.ram,
        data.weight,
        data.touchscreen,
        data.ips,
        ppi,
        data.cpu,
        data.hdd,
        data.ssd,
        data.gpu,
        data.os
    ]).reshape(1, 12)

    price = np.exp(pipe.predict(query)[0])

    return {
        "predicted_price": int(price)
    }
