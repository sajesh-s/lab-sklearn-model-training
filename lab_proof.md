# Lab Proof – sklearn Model Training + Evaluation
**Author:** Sajesh Sankaranarayanan
**Lab:** LAB | sklearn Model Training + Evaluation (Week 1, Day 3)
**Repo:** https://github.com/sajesh-s/lab-sklearn-model-training

---

## 1. Goal and artifacts
**Goal:** <one or two sentences: train and evaluate a KNN classifier on the breast cancer dataset (Part 1), then apply the same workflow to predict Telco customer churn (Part 2).>

**Files:**
- [breast_cancer_knn.ipynb](./breast_cancer_knn.ipynb) – Part 1 (guided)
- [churn_prediction.py](./churn_prediction.py) – Part 2 (unguided)
- [feature_distributions.png](./feature_distributions.png) – Part 1 exploration plot
- [knn_k_comparison.png](./knn_k_comparison.png) – Part 1 K comparison plot
- <add any churn plots here>

**Data:**
- Part 1: `load_breast_cancer()` from sklearn (569 samples, 30 features; 0 = malignant, 1 = benign)
- Part 2: Telco Customer Churn (Kaggle), `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` – <rows × columns after cleaning>

---

## 2. Input / run and evidence

### Part 1 – Breast cancer (KNN, k=5)
**Input:** 80/20 split, `stratify=y`, `random_state=42`, `KNeighborsClassifier(n_neighbors=5)`

**Evidence:**
```
<paste Step 6 output: train/test accuracy, precision, recall, confusion matrix>
```

**K comparison:**
| K | Accuracy | Precision | Recall |
|---|---|---|---|
| 1 | | | |
| 3 | | | |
| 5 | | | |
| 7 | | | |
| 9 | | | |
| 11 | | | |

**Best K:** <value> – **why:** <one sentence>

### Part 2 – Customer churn (KNN)
**Preprocessing steps:**
- <e.g. dropped customerID>
- <e.g. converted TotalCharges to numeric; handled N blank values by …>
- <e.g. Yes/No columns mapped to 1/0; other categories with pd.get_dummies()>
- <scaling: yes/no>

**Input:** 80/20 split, `stratify=y`, `random_state=42`, `n_neighbors=5`

**Evidence:**
```
<paste output: accuracy, precision, recall, confusion matrix, classification report>
```

**K comparison:**
| K | Accuracy | Precision | Recall |
|---|---|---|---|
| 1 | | | |
| 3 | | | |
| 5 | | | |
| 7 | | | |
| 9 | | | |
| 11 | | | |
| 15 | | | |

**Best K:** <value> – **why:** <for churn, recall matters most: catching customers who will leave>

---

## 3. Final output
- **Part 1:** <final model and test accuracy, e.g. "KNN k=?, test accuracy ?%">
- **Part 2:** <final model, accuracy, recall for churners>

**Business recommendations (churn):**
1. <recommendation based on what you saw, e.g. contract type, tenure, monthly charges>
2. <…>

---

## 4. Failure, limitation or open question
<Pick one or more that you actually hit:>
- **Label mix-up:** the instructions say malignant = 1, but in sklearn `target_names` is `['malignant', 'benign']`, so 0 = malignant. The default `precision_score` / `recall_score` measure benign. <what you did, e.g. used `pos_label=0`>
- **Tuning on the test set:** Step 7 picks K using test data, which Tip 1 says to avoid. <what you did or would do, e.g. cross-validation on the training set>
- **No scaling:** KNN uses distances, so large-valued features dominate. <result with/without StandardScaler, if tried>
- **Imbalanced churn data:** ~<X>% of customers churned, so accuracy alone is misleading.
- <any error you hit and how you fixed it>

---

## 5. Reusable rule for next lab
<One short rule, e.g. "Always check target_names before reading precision and recall." or "Scale features before any distance-based model.">
