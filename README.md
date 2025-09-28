# Forest Cover Type Prediction

## Project layout
project/
- data/train.csv, data/test.csv, data/covtype.info
- notebook/EDA.ipynb
- scripts/
  - preprocessing_feature_engineering.py
  - model_selection.py
  - predict.py
- results/
  - plots/
  - best_model.pkl
  - test_predictions.csv

## How to run (from project root)
1. Create environment
   - `conda env create -f environment.yml`  (or pip install -r requirements.txt)

2. Exploratory analysis (notebook)
   - Open `notebook/EDA.ipynb` and run cells to inspect features.

3. Feature engineering & model selection
   - `python scripts/model_selection.py`
   - This produces `results/best_model.pkl`, `results/confusion_matrix.csv`, and plots.

4. Predict on test set (final day)
   - `python scripts/predict.py`
   - This produces `results/test_predictions.csv`.

## Feature engineering summary
- Elevation: log-transformed + categorical bins (Low/Mid/High).
- Hillshade: range, average, light exposure composite.
- Distances: 3D water accessibility, remoteness index, and log-transforms.
- Aspect converted to sin/cos; slope bucketed.
- Constant soil dummies removed.

## Passing criteria checklist
- Train/test splitting with internal holdout (20%) and stratified 5-fold CV for model selection.
- Grid searches include: Gradient Boosting (HistGradientBoosting), Random Forest, KNN, SVM, LogisticRegression.
- Confusion matrix saved as CSV + plotted heatmap.
- Learning curve saved as PNG.
- Best model saved as `results/best_model.pkl`.
