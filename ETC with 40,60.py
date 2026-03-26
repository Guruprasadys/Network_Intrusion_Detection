import numpy as np
import pandas as pd

# ===============================
# LOAD DATA
# ===============================
dataset = pd.read_csv('data1.csv')
X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values

# ===============================
# HANDLE MISSING VALUES
# ===============================
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
X[:, 1:50] = imputer.fit_transform(X[:, 1:50])

# ===============================
# SPLIT DATA
# ===============================
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.6, random_state=0
)

# ===============================
# FEATURE SCALING
# ===============================
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# ===============================
# EXTREME TREE CLASSIFIER
# ===============================
from sklearn.ensemble import ExtraTreesClassifier

classifier = ExtraTreesClassifier(n_estimators=100, random_state=0)
classifier.fit(X_train, y_train)

# ===============================
# PREDICTION
# ===============================
y_pred = classifier.predict(X_test)

# ===============================
# CONFUSION MATRIX
# ===============================
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)

# ===============================
# METRICS CALCULATION
# ===============================
tp = np.sum((y_test == 1) & (y_pred == 1))
tn = np.sum((y_test == 0) & (y_pred == 0))
fp = np.sum((y_test == 0) & (y_pred == 1))
fn = np.sum((y_test == 1) & (y_pred == 0))

# Avoid division by zero
def safe_div(a, b):
    return a / b if b != 0 else 0

tpr = safe_div(tp, tp + fn)   # Sensitivity / Recall
tnr = safe_div(tn, tn + fp)   # Specificity
ppv = safe_div(tp, tp + fp)   # Precision
npv = safe_div(tn, tn + fn)
fpr = safe_div(fp, fp + tn)
fnr = safe_div(fn, tp + fn)
fdr = safe_div(fp, tp + fp)
acc = safe_div(tp + tn, tp + tn + fp + fn)

# ===============================
# PRINT ALL METRICS
# ===============================
print("\nTrue Positive :", tp)
print("True Negative :", tn)
print("False Positive :", fp)
print("False Negative :", fn)

print("\nSensitivity (Recall / TPR) :", tpr)
print("Specificity (TNR) :", tnr)
print("Precision (PPV) :", ppv)
print("Negative Predictive Value (NPV) :", npv)
print("False Positive Rate (FPR) :", fpr)
print("False Negative Rate (FNR) :", fnr)
print("False Discovery Rate (FDR) :", fdr)

print("\nPrecision :", ppv)
print("Recall :", tpr)
print("Overall Accuracy for Classifier :", acc)

# ===============================
# SKLEARN REPORT
# ===============================
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nAccuracy (sklearn):", accuracy_score(y_test, y_pred))