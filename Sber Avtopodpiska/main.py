import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import dill
import pandas as pd


from preprocessor import preprocess_input

app = FastAPI()

# Загрузка модели с проверкой
MODEL_PATH = 'target_action_RandomForest.pkl'
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Модель не найдена: {MODEL_PATH}")

with open(MODEL_PATH, 'rb') as f:
    model_dict = dill.load(f)

model = model_dict['model']


class SberAvtosign(BaseModel):
    utm_source: str
    utm_medium: str
    utm_campaign: str
    utm_adcontent: str
    utm_keyword: str
    device_category: str
    device_os: str
    device_brand: str
    device_screen_resolution: str
    device_browser: str
    geo_country: str
    geo_city: str

class PredictionOutput(BaseModel):
    prediction: int
    probability: float

@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: SberAvtosign):
    try:
        # 1. Преобразуем входные данные в DataFrame
        df = pd.DataFrame([input_data.dict()])

        # 2. Применяем предобработку
        X = preprocess_input(df)

        # 3. Получаем ожидаемые колонки от модели
        expected_columns = model.feature_names_in_  # для sklearn

        # 4. ДОБАВЛЯЕМ недостающие колонки (вместо того, чтобы падать!)
        for col in expected_columns:
            if col not in X.columns:
                X[col] = 0  # значение-заглушка: 0 = отсутствие признака

        # 5. Приводим порядок колонок в соответствие с моделью
        X = X[expected_columns]

        # 6. Проверяем на NaN
        if X.isnull().values.any():
            raise ValueError("Данные содержат пропуски (NaN)")

        # 7. Прогноз
        proba = model.predict_proba(X)[0, 1]
        prediction = int(proba >= 0.5)

        return PredictionOutput(prediction=prediction, probability=float(proba))

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Ошибка при выполнении прогноза: {str(e)}"
        )


@app.get("/status", response_model=dict)
def status():
    return {"message": "I'm OK"}

@app.get("/version", response_model=dict)
def version():
    return model_dict.get('metadata', {"version": "unknown"})
