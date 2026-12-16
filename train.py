import pandas as pd
import joblib
import os
import json
import wandb
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def load_data():
  df = pd.read_csv("data/ai4i2020.csv")
  df = df.rename(columns={
<<<<<<< HEAD
        'Air temperature [K]': 'air_temp_k',
        'Process temperature [K]': 'process_temp_k',
        'Rotational speed [rpm]': 'rotational_speed_rpm',
        'Torque [Nm]': 'torque_nm',
=======
        'Air temperature [K]': 'air_temp_k', 
        'Process temperature [K]': 'process_temp_k', 
        'Rotational speed [rpm]': 'rotational_speed_rpm', 
        'Torque [Nm]': 'torque_nm', 
>>>>>>> b2ffd5395e5c94bc51a82f0912015b29f5c591dd
        'Tool wear [min]': 'tool_wear_min'
  })
  x = pd.DataFrame(df, columns=['air_temp_k', 'process_temp_k', 'rotational_speed_rpm', 'torque_nm', 'tool_wear_min'])
  y = pd.DataFrame(df, columns=['Machine failure'])

  return train_test_split(x, y, test_size=0.2, stratify=y, random_state=42)

def train_model(X_train, y_train):
  api = wandb.Api()
  runs = api.runs(
      "machine-failure-2902695663",
      filters={"display_name": "rf-best"},
  )
  latest_run = sorted(runs, key=lambda r: r.created_at, reverse=True)[0]
  best_config = {k: v for k, v in latest_run.config.items() if not k.startswith("_")}
<<<<<<< HEAD
  # model = RandomForestClassifier(n_estimators=50, max_depth=2, random_state=42)
  model = RandomForestClassifier(**best_config)
=======
  model = RandomForestClassifier(n_estimators=50, max_depth=2, random_state=42)
  # model = RandomForestClassifier(**best_config)
>>>>>>> b2ffd5395e5c94bc51a82f0912015b29f5c591dd
  model.fit(X_train, y_train)
  return model


if __name__ == "__main__":
  x_train, x_test, y_train, y_test = load_data()
  model = train_model(x_train, y_train)

  y_pred = model.predict(x_test)
  metrics = {
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "f1_score": float(f1_score(y_test, y_pred)),
  }

  joblib.dump(model, "model.joblib")
  with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

  print("Saved model.joblib and metrics.json:", metrics)

