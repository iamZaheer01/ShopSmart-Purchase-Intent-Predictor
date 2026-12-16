# ShopSmart Purchase Intent Predictor

A Decision Tree classifier that predicts whether an online shopper will complete a purchase (`Revenue`) from their browsing-session behaviour.

## Files
- `Project_CODE.ipynb` – full pipeline: preprocessing, model training, evaluation, hyperparameter tuning
- `shop_smart_ecommerce.csv` – dataset (~12,330 sessions, 17 features + target)
- `Problem Statement.pdf` – project brief

## Approach
- Train/test split 80/20, stratified (`random_state=42`)
- `ColumnTransformer`: `StandardScaler` for numeric features, `OneHotEncoder` for categorical features
- `DecisionTreeClassifier` with `class_weight="balanced"` to handle class imbalance
- `GridSearchCV` (5-fold, scoring = F1) over `max_depth` and `min_samples_leaf`
- Metrics: F1 score, classification report, confusion matrix

## Dataset
- 12,330 browsing sessions, 17 features (page visits and durations, bounce/exit rates, page values, month, visitor type, etc.)
- Target: `Revenue` (1 = session ended in a purchase)
- Imbalanced: only about 15% of sessions result in a purchase, so accuracy alone is misleading. F1 and recall on the purchase class are used instead.

## Results
Baseline model (`max_depth=6`, `min_samples_leaf=30`), evaluated on the 20% hold-out test set (2,466 sessions):

| Metric (purchase class) | Score |
|---|---|
| F1 | 0.63 |
| Recall | 0.83 |
| Precision | 0.50 |
| Overall accuracy | 0.85 |

Confusion matrix:

| | Predicted no purchase | Predicted purchase |
|---|---|---|
| **Actual no purchase** | 1771 | 313 |
| **Actual purchase** | 64 | 318 |

GridSearchCV (5-fold, scoring = F1) picked `max_depth=4` and `min_samples_leaf=50`, with a cross-validated F1 of 0.634.

**Tuned model on the test set:** F1 0.62, recall 0.83 (318 of 382 buyers caught, 321 false positives). It performs about the same as the baseline while being a simpler, shallower tree (depth 4), which makes it easier to interpret.

### What drives purchases
![Feature importance](feature_importance.png)

- **PageValues** carries most of the predictive power: shoppers who view pages that historically lead to a sale are far more likely to buy.
- **November** sessions show higher purchase intent (holiday shopping season).
- Time spent on product pages and exit rates play a smaller role.

### Decision tree (top 3 levels)
![Decision tree](decision_tree.png)

**Takeaway:** the model catches 83% of real buyers (318 of 382), at the cost of flagging some non-buyers (313 false positives). That trade-off suits use cases like targeting discounts or retargeting ads at likely buyers, where missing a buyer costs more than a wasted nudge.

## Tech stack
Python, pandas, NumPy, scikit-learn

## Run
```bash
pip install -r requirements.txt
jupyter notebook "Project_CODE.ipynb"
```

## License
MIT, see [LICENSE](LICENSE).
