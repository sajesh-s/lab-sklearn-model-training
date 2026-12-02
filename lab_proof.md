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

Step 1: Checkpoint: Verify that your dataset loads correctly and you can see the feature names and target distribution.
```
Dataset type: <class 'sklearn.utils._bunch.Bunch'>
Number of samples: 569
Number of features: 30
Target classes: ['malignant' 'benign']

First few rows:
   mean radius  mean texture  mean perimeter  mean area  mean smoothness  \
0        17.99         10.38          122.80     1001.0          0.11840   
1        20.57         17.77          132.90     1326.0          0.08474   
2        19.69         21.25          130.00     1203.0          0.10960   
3        11.42         20.38           77.58      386.1          0.14250   
4        20.29         14.34          135.10     1297.0          0.10030   

   mean compactness  mean concavity  mean concave points  mean symmetry  \
0           0.27760          0.3001              0.14710         0.2419   
1           0.07864          0.0869              0.07017         0.1812   
2           0.15990          0.1974              0.12790         0.2069   
3           0.28390          0.2414              0.10520         0.2597   
4           0.13280          0.1980              0.10430         0.1809   

   mean fractal dimension  ...  worst texture  worst perimeter  worst area  \
0                 0.07871  ...          17.33           184.60      2019.0   
1                 0.05667  ...          23.41           158.80      1956.0   
...
0    212
Name: count, dtype: int64
Malignant (1): 357
Benign (0): 212
```

Step 2: Checkpoint: Verify that you can see the statistical summary and the visualization shows clear differences between benign and malignant samples.
```
==================================================
BASIC STATISTICS
==================================================
       mean radius  mean texture  mean perimeter    mean area  \
count   569.000000    569.000000      569.000000   569.000000   
mean     14.127292     19.289649       91.969033   654.889104   
std       3.524049      4.301036       24.298981   351.914129   
min       6.981000      9.710000       43.790000   143.500000   
25%      11.700000     16.170000       75.170000   420.300000   
50%      13.370000     18.840000       86.240000   551.100000   
75%      15.780000     21.800000      104.100000   782.700000   
max      28.110000     39.280000      188.500000  2501.000000   

       mean smoothness  mean compactness  mean concavity  mean concave points  \
count       569.000000        569.000000      569.000000           569.000000   
mean          0.096360          0.104341        0.088799             0.048919   
std           0.014064          0.052813        0.079720             0.038803   
min           0.052630          0.019380        0.000000             0.000000   
25%           0.086370          0.064920        0.029560             0.020310   
50%           0.095870          0.092630        0.061540             0.033500   
75%           0.105300          0.130400        0.130700             0.074000   
max           0.163400          0.345400        0.426800             0.201200   

       mean symmetry  mean fractal dimension  ...  worst texture  \
...
==================================================
FEATURE DISTRIBUTIONS
==================================================
Saved visualization to 'feature_distributions.png'
```
![alt text](image.png)

Step 3: Checkpoint: Verify that your train/test split maintains similar proportions of benign and malignant cases in bot
```
Features shape: (569, 30)
Target shape: (569,)

==================================================
DATA SPLIT
==================================================
Training set size: 455 samples
Test set size: 114 samples
Training features: 30
Test features: 30

Training set target distribution:
target
1    285
0    170
Name: count, dtype: int64
  Benign (0): 170 (37.4%)
  Malignant (1): 285 (62.6%)

Test set target distribution:
target
1    72
0    42
Name: count, dtype: int64
  Benign (0): 42 (36.8%)
  Malignant (1): 72 (63.2%)
```
Step 4: Checkpoint: Verify that the model trains successfully and you understand how KNN works conceptually.
```
KNN classifier trained successfully!
Number of neighbors (k): 5
```
Step 5:
```
```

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
