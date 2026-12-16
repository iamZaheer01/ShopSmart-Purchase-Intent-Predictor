# ShopSmart Purchase Intent Predictor

A Decision Tree classifier that predicts whether an online shopper will complete a purchase (`Revenue`) from their browsing-session behaviour.

## Files
- `Project CODE.ipynb` – full pipeline: preprocessing, model training, evaluation, hyperparameter tuning
- `shop_smart_ecommerce.csv` – dataset (~12,330 sessions, 17 features + target)
- `Problem Statement.pdf` – project brief

## Approach
- Train/test split 80/20, stratified (`random_state=42`)
- `ColumnTransformer`: `StandardScaler` for numeric features, `OneHotEncoder` for categorical features
- `DecisionTreeClassifier` with `class_weight="balanced"` to handle class imbalance
- `GridSearchCV` (5-fold, scoring = F1) over `max_depth` and `min_samples_leaf`
- Metrics: F1 score, classification report, confusion matrix

## Tech stack
Python, pandas, NumPy, scikit-learn

## Run
```bash
pip install pandas numpy scikit-learn jupyter
jupyter notebook "Project CODE.ipynb"
```
