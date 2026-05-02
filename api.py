import pandas as pd
import json
import io
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, UploadFile, File
from catboost import CatBoostRegressor

# --- In-memory storage ---
storage = {
    "geo_districts": None,
    "history_full": None,
    "test_x": None,
    "extra_data": None
}

# --- Data cleaning ---
def apply_iqr_cleaning(df: pd.DataFrame):
    df = df.copy()
    numeric_df = df.select_dtypes(include=['number'])
    non_numeric_df = df.select_dtypes(exclude=['number'])

    if not numeric_df.empty:
        numeric_df = numeric_df.interpolate(method='linear', limit_direction='both')

        # Replace outliers using IQR method
        for col in numeric_df.columns:
            Q1, Q3 = numeric_df[col].quantile(0.25), numeric_df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower, upper = Q1 - 1.5*IQR, Q3 + 1.5*IQR
            numeric_df.loc[
                (numeric_df[col] < lower) | (numeric_df[col] > upper),
                col
            ] = numeric_df[col].median()

    return pd.concat([numeric_df, non_numeric_df], axis=1)

# --- Feature transformation for different prediction horizons ---
def transform_features(df: pd.DataFrame, model_type: str):
    X = df.copy()

    if "date" in X.columns:
        X["date"] = pd.to_datetime(X["date"])

    # Ensure all hourly features exist
    if model_type in ["7d", "1m"]:
        for i in range(24):
            if f"hour_{i}" not in X.columns:
                X[f"hour_{i}"] = 0

    if model_type == "24h":
        return X.drop(columns=[f"hour_{i}" for i in range(24)], errors="ignore")

    elif model_type == "7d":
        # Convert hourly data to daily aggregates
        processed = pd.melt(
            X,
            id_vars=["municipality", "date", "day", "month", "year",
                     "precipitation", "temp", "tmax", "tmin",
                     "solar_radiation", "wind_speed", "wind_direction"],
            var_name="hour_temp",
            value_name="consumption"
        )

        daily = processed.groupby(["municipality", "date"]).agg({
            "month": "first",
            "year": "first",
            "day": "first",
            "precipitation": "mean",
            "temp": "mean",
            "tmax": "mean",
            "tmin": "mean",
            "solar_radiation": "mean",
            "wind_speed": "mean",
            "wind_direction": "mean",
            "consumption": "sum"
        }).reset_index()

        # Generate lag features for 7 days
        for i in range(7):
            for f in ["consumption", "temp", "precipitation",
                      "tmax", "tmin", "solar_radiation",
                      "wind_speed", "wind_direction"]:
                daily[f"{f}_day_{i+1}"] = daily[f].shift(-i).ffill()

        return daily.drop(columns=[
            "consumption", "precipitation", "temp",
            "tmax", "tmin", "solar_radiation",
            "wind_speed", "wind_direction"
        ])

    elif model_type == "1m":
        # Aggregate to monthly level
        processed = pd.melt(
            X,
            id_vars=["municipality", "date", "day", "month", "year",
                     "precipitation", "temp", "tmax", "tmin",
                     "solar_radiation", "wind_speed", "wind_direction"],
            var_name="hour_temp",
            value_name="consumption"
        )

        monthly = processed.groupby([
            "municipality",
            processed["date"].dt.to_period("M")
        ]).agg({
            "month": "first",
            "year": "first",
            "precipitation": "mean",
            "temp": "mean",
            "tmax": "mean",
            "tmin": "mean",
            "solar_radiation": "mean",
            "wind_speed": "mean",
            "wind_direction": "mean",
            "consumption": "sum"
        }).reset_index()

        return monthly

    return X

# --- App lifecycle ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load geo data
    try:
        with open("districts.geojson", "r", encoding='utf-8') as f:
            storage["geo_districts"] = json.load(f)
    except Exception as e:
        print(f"GeoJSON load error: {e}")

    # Load and preprocess historical data
    if os.path.exists("history_X.csv") and os.path.exists("history_y.csv"):
        try:
            h_x = pd.read_csv("history_X.csv")
            h_y = pd.read_csv("history_y.csv")

            if "Unnamed: 0" in h_y.columns:
                h_y = h_y.drop(columns=["Unnamed: 0"])

            combined = pd.concat([h_x, h_y], axis=1)
            storage["history_full"] = apply_iqr_cleaning(combined)

            print("Historical data loaded")
        except Exception as e:
            print(f"History processing error: {e}")

    yield

app = FastAPI(title="Energy System API", lifespan=lifespan)

# --- Upload endpoints ---
@app.post("/api/v1/upload-test")
async def upload_test(x_file: UploadFile = File(...)):
    x_df = pd.read_csv(io.BytesIO(await x_file.read()))
    storage["test_x"] = apply_iqr_cleaning(x_df)
    return {"status": "X_test загружен"}

@app.post("/api/v1/upload-extra")
async def upload_extra(extra_file: UploadFile = File(...)):
    df = pd.read_csv(io.BytesIO(await extra_file.read()))
    storage["extra_data"] = df
    return {"status": "Дополнительный датасет загружен"}

# --- Main prediction / data endpoint ---
@app.get("/api/v1/get-map-data")
async def get_map_data(mode: str, level: str, date: str, hour: int = 0, month: int = 1):

    df_source = storage["history_full"] if mode == "Историческое" else storage["test_x"]

    if df_source is None:
        raise HTTPException(status_code=400, detail="Данные не загружены.")

    m_type = {"Час": "24h", "День": "7d", "Месяц": "1m"}[level]

    df = df_source.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["municipality"] = df["municipality"].astype(str).str.strip()

    # --- Historical mode ---
    if mode == "Историческое":

        if level == "Час":
            res = df[df["date"].dt.strftime('%Y-%m-%d') == date] \
                .set_index("municipality")[f"hour_{hour}"]

        elif level == "День":
            res = df[df["date"].dt.strftime('%Y-%m-%d') == date] \
                .set_index("municipality")[[f"hour_{i}" for i in range(24)]] \
                .sum(axis=1)

        else:
            res = df[df["month"] == month] \
                .groupby("municipality")[[f"hour_{i}" for i in range(24)]] \
                .sum().sum(axis=1)

    # --- Prediction mode ---
    else:
        model_map = {
            "Час": "catboost_model_24.cbm",
            "День": "catboost_model_7day.cbm",
            "Месяц": "catboost_model_1month.cbm"
        }

        model = CatBoostRegressor().load_model(model_map[level])

        X_p = transform_features(df, m_type)

        # Ensure municipality is numeric for model
        if "municipality" in X_p.columns:
            try:
                X_p["municipality"] = X_p["municipality"].astype(float).astype(int)
            except:
                pass

        features_for_model = X_p.drop(columns=["date"], errors="ignore")

        preds = model.predict(features_for_model)
        X_p["pred"] = preds if level != "Час" else preds[:, hour]

        # Filter by selected date
        if level in ["Час", "День"]:
            X_p = X_p[X_p["date"].dt.strftime('%Y-%m-%d') == date]
        else:
            month = int(date.split('-')[1])
            X_p = X_p[X_p["month"] == month]

        res = X_p.groupby("municipality")["pred"].mean()

    # Decode region labels if encoder is available
    import joblib
    try:
        if not res.empty:
            le = joblib.load('region_encoder.pkl')
            if str(res.index[0]).strip().isdigit():
                res.index = le.inverse_transform(res.index.astype(int))
    except Exception as e:
        print(f"Region decoding error: {e}")

    if not res.empty:
        res.index = res.index.astype(str).str.strip()

    return res.to_dict()

@app.get("/api/v1/geojson")
async def get_geo():
    return storage["geo_districts"]

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)