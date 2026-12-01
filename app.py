import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from catboost import CatBoostRegressor
from fastapi import FastAPI


def load_artifacts():
    model_dir = Path(__file__).resolve().parent / "models"

    model = CatBoostRegressor()
    model.load_model(str(model_dir / "catboost.cbm"))

    with open(model_dir / "metadata.json", encoding="utf-8") as file:
        metadata = json.load(file)

    return model, metadata


@asynccontextmanager
async def lifespan(app: FastAPI):
    model, metadata = await asyncio.to_thread(load_artifacts)

    app.state.model = model
    app.state.metadata = metadata

    yield

app = FastAPI(lifespan=lifespan)

@app.get('/health')
def health():
    return {
        'status': 'ok',
        "model_loaded": app.state.model is not None,
    }


from pydantic import BaseModel, Field


class carinput(BaseModel):
    mark: str = Field(min_length=1)
    year: int = Field(ge=1900)
    mileage: int = Field(ge=0)

    owners: int = Field(ge=1)
    model: str = Field(min_length=1)
    region: str = Field(min_length=1)

    steering_wheel: str
    gear_type: str
    engine: str
    transmission: str

    power: int = Field(gt=0)
    displacement: float | None = Field(default=None, gt=0)

    characteristics: str
    color: str
    body_type_type: str
    body_type_name: str

    complectation: str | None = None
    super_gen_name: str | None = None
    super_gen_year_from: int = Field(ge=1900)
    super_gen_year_to: int | None = Field(default=None, ge=1900)


@app.post('/predict')
def predict(car:carinput):
    metadata = app.state.metadata

    X = pd.DataFrame(
        [car.model_dump()],
        columns=metadata['features']
    )

    categorical_cols = metadata['categorical_features']

    for col in categorical_cols:
        X[col] = X[col].fillna('unknown').astype(str)

    numeric_cols = [
        col for col in metadata['features']
        if col not in categorical_cols
    ]
    X[numeric_cols] = X[numeric_cols].astype(float)

    prediction = app.state.model.predict(X)

    return {
        "predicted_price": float(prediction[0]),
        "currency": "RUB",
    }

