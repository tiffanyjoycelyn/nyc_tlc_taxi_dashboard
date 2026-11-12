"""Optional local training/simulation from a trusted NYC TLC Parquet file.

This code is NEVER executed in the cloud snapshot-only deployment unless a
Parquet file is explicitly placed into data/private (a gitignored folder).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NUM_FEATURES = ["trip_distance", "passenger_count", "pickup_hour", "day_of_week", "is_weekend", "is_night", "is_rush_hour"]
CAT_FEATURES = ["PULocationID", "DOLocationID", "payment_type"]
FEATURES = NUM_FEATURES + CAT_FEATURES


def sample_and_train(parquet_file: str, sample_size: int = 20_000) -> dict:
    import duckdb
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    if not (1_000 <= sample_size <= 100_000):
        raise ValueError("Sampel harus antara 1.000 dan 100.000 baris.")

    # Read only a limited sample into pandas, not the full multi-million-row file.
    query = """
    SELECT tpep_pickup_datetime, tpep_dropoff_datetime, trip_distance,
           passenger_count, PULocationID, DOLocationID, payment_type, fare_amount
    FROM read_parquet(?)
    WHERE PULocationID BETWEEN 1 AND 263
      AND DOLocationID BETWEEN 1 AND 263
      AND trip_distance > 0 AND fare_amount > 0
      AND date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime) > 0
      AND date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime) <= 10800
    ORDER BY hash(tpep_pickup_datetime, PULocationID, DOLocationID)
    LIMIT ?
    """
    with duckdb.connect(database=":memory:") as con:
        df = con.execute(query, [parquet_file, int(sample_size)]).df()
    if len(df) < 1000:
        raise ValueError("Baris valid tidak mencukupi untuk pelatihan.")
    df["tpep_pickup_datetime"] = pd.to_datetime(df["tpep_pickup_datetime"],errors="coerce")
    df["tpep_dropoff_datetime"] = pd.to_datetime(df["tpep_dropoff_datetime"],errors="coerce")
    df["trip_duration_minutes"] = (df.tpep_dropoff_datetime - df.tpep_pickup_datetime).dt.total_seconds() / 60
    df = df.dropna(subset=["tpep_pickup_datetime", "trip_duration_minutes"])
    df["pickup_hour"] = df.tpep_pickup_datetime.dt.hour
    df["day_of_week"] = df.tpep_pickup_datetime.dt.dayofweek
    df["is_weekend"] = df.day_of_week.isin([5,6]).astype(int)
    df["is_night"] = df.pickup_hour.isin([22,23,0,1,2,3,4,5]).astype(int)
    df["is_rush_hour"] = (df.day_of_week.lt(5) & df.pickup_hour.isin([7,8,9,16,17,18])).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df["trip_duration_minutes"], test_size=0.2, random_state=42
    )
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer",SimpleImputer(strategy="median"))]),NUM_FEATURES),
        ("cat",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),
                          ("encode", OneHotEncoder(handle_unknown="ignore"))]),CAT_FEATURES),
    ])
    model = Pipeline([
        ("preprocess",pre),
        ("rf",RandomForestRegressor(n_estimators=50,max_depth=14,min_samples_leaf=3,random_state=42,n_jobs=-1)),
    ])
    model.fit(X_train,y_train)
    prediction = model.predict(X_test)
    return {
        "model": model,
        "n_train":len(X_train),"n_test":len(X_test),
        "mae":float(mean_absolute_error(y_test,prediction)),
        "rmse":float(np.sqrt(mean_squared_error(y_test,prediction))),
        "r2":float(r2_score(y_test,prediction)),
    }
