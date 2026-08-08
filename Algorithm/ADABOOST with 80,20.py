import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score, classification_report
)
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

# ===============================
# LOAD DATA
# ===============================
dataset = pd.read_csv('data1.csv')
X = dataset.iloc[:, :-1]
y = dataset.iloc[:, -1]

# ===============================
# HANDLE MISSING VALUES
# ===============================
imputer = SimpleImputer(strategy='mean')
X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# ===============================
# LABEL ENCODING
# ===============================
labelencoder_y = LabelEncoder()
y = labelencoder_y.fit_transform(y)
class_names = labelencoder_y.classes_

# ===============================
# FEATURE SCALING
# ===============================
scaler = StandardScaler()
X = scaler.fit_transform(X)

# ===============================
# TRAIN/TEST SPLIT (80:20)
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0, stratify=y
)

# ===============================
# BALANCE TRAINING DATA (SMOTE)
# ===============================
sm = SMOTE(random_state=0)
X_train, y_train = sm.fit_resample(X_train, y_train)

# ===============================
# ADABOOST CLASSIFIER
# ===============================
# Using DecisionTreeClassifier as base estimator (common in IDS literature)
base_estimator = DecisionTreeClassifier(max_depth=1, random_state=0)
classifier = AdaBoostClassifier(
    estimator=base_estimator,
    n_estimators=100,
    learning_rate=1.0,
    random_state=0
)
classifier.fit(X_train, y_train)

# ===============================
# PREDICTION
# ===============================
y_pred = classifier.predict(X_test)

# ===============================
# CONFUSION MATRIX
# ===============================
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)

# ===============================
# OVERALL METRICS
# ===============================
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='weighted')
rec = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

print("\nOverall Accuracy : {:.4f}".format(acc))
print("Overall Precision : {:.4f}".format(prec))
print("Overall Recall : {:.4f}".format(rec))
print("Overall F1 Score : {:.4f}".format(f1))

# ===============================
# CLASS-WISE METRICS
# ===============================
report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
print("\nClass-wise Metrics (Precision, Recall, F1):\n")
for cls in class_names:
    print(f"{cls:15} | Precision: {report[cls]['precision']:.4f} | "
          f"Recall: {report[cls]['recall']:.4f} | "
          f"F1-Score: {report[cls]['f1-score']:.4f}")

# ===============================
# FULL CLASSIFICATION REPORT
# ===============================
print("\nDetailed Classification Report:\n")
print(classification_report(y_test, y_pred, target_names=class_names))

# ===============================
# CONFUSION MATRIX HEATMAP
# ===============================
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix - AdaBoost (80:20 Split)')
plt.show()
