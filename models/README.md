# Models

Trained model files are saved here by `main.py` and `src/tune.py`.
These files are git-ignored due to their size.

## Files Generated
- `scaler.pkl`                  — fitted StandardScaler
- `logistic_regression.pkl`     — baseline LR model
- `random_forest.pkl`           — baseline RF model
- `svm.pkl`                     — baseline SVM model
- `knn.pkl`                     — baseline KNN model
- `xgboost.pkl`                 — baseline XGBoost model
- `best_logistic_regression.pkl`— tuned LR (GridSearchCV)
- `best_random_forest.pkl`      — tuned RF
- `best_svm.pkl`                — tuned SVM
- `best_knn.pkl`                — tuned KNN
- `best_xgboost.pkl`            — tuned XGBoost

## Usage
```python
import joblib
model  = joblib.load("models/best_logistic_regression.pkl")
scaler = joblib.load("models/scaler.pkl")
```
