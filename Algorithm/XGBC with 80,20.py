import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Importing the dataset
dataset = pd.read_csv('data1.csv')
X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values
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
from xgboost import XGBClassifier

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
# XGBOOST CLASSIFIER
# ===============================
classifier = XGBClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=0,
    use_label_encoder=False,
    eval_metric='logloss'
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
plt.title('Confusion Matrix - XGBoost (80:20 Split)')
plt.show()





from sklearn.impute import SimpleImputer
imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
imputer.fit(X[:, 1:50])
X[:, 1:50] = imputer.transform(X[:, 1:50])


# Splitting the dataset into the Training set and Test set
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 0)


# Feature Scaling
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

#XGB
from xgboost import XGBClassifier
classifier = XGBClassifier()
classifier.fit(X_train, y_train)

y_pred=classifier.predict(X_test)

# Making the Confusion Matrix
from sklearn.metrics import confusion_matrix, accuracy_score
cm = confusion_matrix(y_test, y_pred)
print(cm)
accuracy_score(y_test, y_pred)


from sklearn.metrics import classification_report
#print ('Accuracy for Logistic Regression Classifier :', accuracy_score(y_test,  y_pred))
#print ('\n confussion matrix for Logistic Regression Classifier:\n',confusion_matrix(y_test,  y_pred))

print(classification_report(y_test, y_pred))

# True Positive (TP): we predict a label of 1 (positive), and the true label is 1.
tp = np.sum(np.logical_and(y_test == 1, y_pred == 1))
 
# True Negative (TN): we predict a label of 0 (negative), and the true label is 0.
tn = np.sum(np.logical_and(y_test == 0, y_pred == 0))
 
# False Positive (FP): we predict a label of 1 (positive), but the true label is 0.
fp = np.sum(np.logical_and(y_test == 1, y_pred == 0))
 
# False Negative (FN): we predict a label of 0 (negative), but the true label is 1.
fn = np.sum(np.logical_and(y_test == 0, y_pred== 1))

# Sensitivity, hit rate, recall, or true positive rate
tpr = tp/(tp+fn)
# Specificity or true negative rate
tnr = tn/(tn+fp) 
# Precision or positive predictive value
ppv = tp/(tp+fp)
# Negative predictive value
npv = tn/(tn+fn)
# Fall out or false positive rate
fpr = fp/(fp+tn)
# False negative rate
fnr = fn/(tp+fn)
# False discovery rate
fdr = fp/(tp+fp)

# Overall accuracy
acc = (tp+tn)/(tp+fp+fn+tn)

if tp>0:
  precision=float(tp)/(tp+fp)
  recall=float(tp)/(tp+fn)
  
print ('\n confussion matrix for Logistic Regression Classifier:\n',confusion_matrix(y_test,  y_pred))
print('\nTrue Positive : %d'%(tp))
print('\nTrue Negative : %d'%(tn))
print('\nFalse Positive : %d'%(fp))
print('\nFalse Negative : %d'%(fn))
print('\nSensitivity, hit rate, recall, or true positive rate : %f' %(tpr))
print('\nSpecificity or true negative rate : %f' %(tnr))
print('\nPrecision or positive predictive value : %f' %(ppv))
print('\nNegative predictive value : %f'%(npv))
print('\nFall out or false positive rate: %f' %(fpr))
print('\nFalse negative rate : %f' %(fnr))
print('\nFalse discovery rate : %f' %(fdr))
print('\nPrecision : %f' %(fnr))
print('\nRecall : %f' %(fdr))
print('\nOverall accuracy for Classifier : %f' %(acc))
