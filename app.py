
from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()
model = joblib.load("model.joblib")
CLASSES = ['success', 'failure']

class Features(BaseModel):
  unit_id : str
  air_temp_k: float
  process_temp_k: float
  rotational_speed_rpm: float
  torque_nm: float
  tool_wear_min: float
    

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(f: Features):
  y = int(model.predict([f.air_temp_k, f.process_temp_k, f.rotational_speed_rpm, f.torque_nm, f.tool_wear_min])[0])
  return {"prediction": y, "label": CLASSES[y]}
