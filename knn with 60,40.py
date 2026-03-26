import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Importing the dataset
dataset = pd.read_csv('data1.csv')
X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values


from sklearn.impute import SimpleImputer
imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
imputer.fit(X[:, 1:50])
X[:, 1:50] = imputer.transform(X[:, 1:50])


# Splitting the dataset into the Training set and Test set
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.4, random_state = 0)


# Feature Scaling
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)


# KNeighborsClassifier
from sklearn.neighbors import KNeighborsClassifier
k = 3  # Number of neighbors
knn_classifier = KNeighborsClassifier(n_neighbors=k)
knn_classifier.fit(X_train, y_train)

# Predicting the Test set results
y_pred = knn_classifier.predict(X_test)


# Making the Confusion Matrix
from sklearn.metrics import confusion_matrix, accuracy_score
cm = confusion_matrix(y_test, y_pred)
print(cm)
print("Accuracy :", accuracy_score(y_test, y_pred))


from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))


# -------------------------------
# Correct Manual Metrics
# -------------------------------

# True Positive (TP)
tp = np.sum((y_test == 1) & (y_pred == 1))

# True Negative (TN)
tn = np.sum((y_test == 0) & (y_pred == 0))

# False Positive (FP)  ✅ FIXED
fp = np.sum((y_test == 0) & (y_pred == 1))

# False Negative (FN)  ✅ FIXED
fn = np.sum((y_test == 1) & (y_pred == 0))


# Sensitivity / Recall
tpr = tp/(tp+fn)

# Specificity
tnr = tn/(tn+fp)

# Precision
ppv = tp/(tp+fp)

# Negative predictive value
npv = tn/(tn+fn)

# Fall out / False positive rate
fpr = fp/(fp+tn)

# False negative rate
fnr = fn/(tp+fn)

# False discovery rate
fdr = fp/(tp+fp)

# Overall accuracy
acc = (tp+tn)/(tp+fp+fn+tn)


# -------------------------------
# Printing (All 14 Statements)
# -------------------------------

print ('\n Confusion matrix for KNN Classifier:\n', confusion_matrix(y_test,  y_pred))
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
print('\nPrecision : %f' %(ppv))      # ✅ FIXED
print('\nRecall : %f' %(tpr))        # ✅ FIXED
print('\nOverall accuracy for Classifier : %f' %(acc))
