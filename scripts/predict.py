# scripts/predict.py
import os
import joblib
import pandas as pd
from preprocessing_feature_engineering import load_data, create_features

DATA_DIR = os.path.join("..", "data")
RESULTS_DIR = os.path.join("..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

def main():
    test = load_data(os.path.join(DATA_DIR, "test.csv"))
    test_e = create_features(test)

    # Load model
    model = joblib.load(os.path.join(RESULTS_DIR, "best_model.pkl"))

    # Prepare X_test: same columns processing happens inside the pipeline (preprocessor)
    X_test = test_e  # pipeline includes preprocessor and estimator

    preds = model.predict(X_test)

    out = pd.DataFrame({"Cover_Type": preds})
    out.to_csv(os.path.join(RESULTS_DIR, "test_predictions.csv"), index=False)
    print("Saved test_predictions.csv")

if __name__ == "__main__":
    main()
