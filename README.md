# Hyperparameter Tuning & Nested Cross-Validation Report

## Dataset Overview
- Training samples: 3,600  
- Test samples: 900  
- Target imbalance (Churn rate): 16.36%  

The dataset exhibits moderate class imbalance, making F1-score a more appropriate evaluation metric than accuracy due to its sensitivity to minority class performance.

---

# PART 1 — GridSearchCV Results

A 5-fold stratified cross-validation GridSearchCV was performed over 45 hyperparameter combinations (225 total model fits).

### Best Model Configuration
- `max_depth`: 5  
- `min_samples_split`: 10  
- `n_estimators`: 200  

### Performance
- Best Inner CV F1-score: **0.5017**

### Interpretation

The results indicate that moderate tree depth (max_depth=5) provides the best balance between bias and variance. Deeper trees did not improve performance, suggesting diminishing returns and potential overfitting at higher complexity levels.

Increasing `n_estimators` improved stability slightly, but the gain becomes marginal beyond 100–200 trees.

The optimal `min_samples_split=10` introduces mild regularization, preventing overly specific splits and improving generalization.

Overall, the model shows a plateau in performance, indicating that additional model complexity does not significantly improve predictive power on this dataset.

---

# PART 2 — Nested Cross-Validation

Nested cross-validation was used to estimate generalization performance while accounting for hyperparameter selection bias.

## Random Forest (Small Grid)

| Metric | Value |
|--------|------|
| Inner CV F1 | 0.4920 |
| Outer CV F1 | 0.4848 |
| Bias Gap | +0.0072 |

### Interpretation
The Random Forest model shows a small positive gap between inner and outer scores, indicating mild selection bias. This is expected due to hyperparameter tuning on the inner folds, but the effect remains limited due to the inherent stability of ensemble methods (bagging reduces variance).

---

## Decision Tree (Large Grid)

| Metric | Value |
|--------|------|
| Inner CV F1 | 0.4689 |
| Outer CV F1 | 0.4691 |
| Bias Gap | -0.0002 |

### Interpretation
The Decision Tree model shows virtually no gap between inner and outer performance, suggesting that the large hyperparameter search space did not lead to meaningful overfitting to the validation folds.

Despite having a larger grid (higher model flexibility), the tree’s high variance is not reflected in selection bias here, likely due to averaging effects across folds and relatively stable data splits.

---

# Comparative Analysis

- Random Forest achieves slightly higher overall performance and shows a small but positive selection bias.
- Decision Tree exhibits lower performance but nearly zero bias gap.
- The results confirm that ensemble methods provide more stable generalization behavior under hyperparameter tuning.

---

# Key Insights

1. **Model Stability**
   - Random Forest is more stable across folds due to ensemble averaging.
   - Decision Tree is more sensitive but did not exhibit strong overfitting in this setup.

2. **Selection Bias**
   - Small but measurable in Random Forest.
   - Negligible in Decision Tree despite larger search space.

3. **Generalization**
   - Both models achieve similar outer CV performance (~0.47–0.48 F1).
   - Indicates limited predictive signal in current feature set.

---

# Conclusion

Nested cross-validation confirms that GridSearchCV provides slightly optimistic estimates of model performance, particularly for ensemble models. However, the magnitude of selection bias is small in this case, suggesting that the hyperparameter search space is reasonably controlled.

Overall, Random Forest provides the best balance between performance and stability for this dataset, while Decision Tree serves as a higher-variance baseline with comparable generalization performance.