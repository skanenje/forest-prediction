# scripts/preprocessing_feature_engineering.py
"""
Preprocessing & Feature Engineering utilities for Forest CoverType project.

Functions:
 - load_data(path)
 - create_features(df)  -> returns df with engineered features (not one-hot encoded)
 - get_feature_lists(df) -> (numeric_features, categorical_features)
 - build_preprocessor(numeric_features, categorical_features) -> ColumnTransformer
 - save_engineered(df, path)
"""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

def load_data(path):
    return pd.read_csv(path)

def create_features(df):
    df = df.copy()
    # --- Elevation transforms ---
    df["Elevation_log"] = np.log1p(df["Elevation"])

    # Zones/bins
    def categorize_elevation(elev):
        if elev < 2500:
            return "Low"
        elif 2500 <= elev < 3000:
            return "Mid"
        else:
            return "High"
    df["Elevation_zone"] = df["Elevation"].apply(categorize_elevation)

    # --- Hillshade combos ---
    df["Hillshade_range"] = df["Hillshade_Noon"] - df["Hillshade_9am"]
    df["Hillshade_avg"] = (df["Hillshade_9am"] + df["Hillshade_Noon"] + df["Hillshade_3pm"]) / 3.0
    # Light exposure score: simple weighted sum (weights can be tuned)
    df["Light_Exposure"] = (0.25*df["Hillshade_9am"] + 0.5*df["Hillshade_Noon"] + 0.25*df["Hillshade_3pm"])

    # --- Distance interactions ---
    df["Water_Accessibility"] = np.sqrt(df["Horizontal_Distance_To_Hydrology"]**2 + df["Vertical_Distance_To_Hydrology"]**2)
    df["Remoteness_Index"] = (df["Horizontal_Distance_To_Roadways"] + df["Horizontal_Distance_To_Fire_Points"]) / 2.0

    # log-transform heavily skewed dist-like features (add 1)
    for col in [
        "Horizontal_Distance_To_Hydrology",
        "Horizontal_Distance_To_Roadways",
        "Horizontal_Distance_To_Fire_Points",
        "Water_Accessibility",
        "Remoteness_Index"
    ]:
        df[col + "_log"] = np.log1p(df[col])

    # --- Aspect circular transform ---
    radians = np.deg2rad(df["Aspect"])
    df["Aspect_sin"] = np.sin(radians)
    df["Aspect_cos"] = np.cos(radians)

    # --- Slope categorization ---
    def slope_cat(s):
        if s < 5:
            return "Gentle"
        elif s < 15:
            return "Moderate"
        else:
            return "Steep"
    df["Slope_cat"] = df["Slope"].apply(slope_cat)

    # --- Drop constant soil columns (if any) to reduce noise ---
    soil_cols = [c for c in df.columns if c.startswith("Soil_Type")]
    # detect constant columns (0 variance)
    const_soils = [c for c in soil_cols if df[c].nunique() <= 1]
    if const_soils:
        df = df.drop(columns=const_soils)

    # Note: keep binary wilderness and (remaining) soil dummies as-is for pipelines
    return df

def get_feature_lists(df):
    # Exclude target if present
    X = df.drop(columns=["Cover_Type"]) if "Cover_Type" in df.columns else df.copy()
    # numeric pipes: all numeric columns except binary encoded soil/wilderness and categorical new columns
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    # treat these as categorical (strings)
    categorical = [c for c in X.columns if c in ["Elevation_zone", "Slope_cat"]]
    # remove them from numeric if present
    numeric = [c for c in numeric if c not in categorical]
    return numeric, categorical

def build_preprocessor(numeric_features, categorical_features):
    # numeric pipeline: impute -> scale
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ], remainder="passthrough")  # passthrough ensures remaining binary soils/wilderness kept
    return preprocessor

def save_engineered(df, path):
    df.to_csv(path, index=False)

if __name__ == "__main__":
    # quick sanity run
    import os
    p = os.path.join("..", "data", "train.csv")
    df = load_data(p)
    df_e = create_features(df)
    out = os.path.join("..", "data", "train_engineered.csv")
    save_engineered(df_e, out)
    print("Wrote", out)
