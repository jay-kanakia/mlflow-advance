import pandas as pd
import numpy as np
import mlflow
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score,recall_score,accuracy_score,confusion_matrix,f1_score

iris=load_iris()
X=iris.data
y=iris.target

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

n_estimators=100
max_depth=15

mlflow.autolog()
mlflow.set_experiment('iris_rf')
with mlflow.start_run(run_name='auto_log_exp'):

    rfc=RandomForestClassifier(n_estimators=n_estimators,max_depth=max_depth)
    rfc.fit(X_train,y_train)
    y_pred=rfc.predict(X_test)

    mlflow.log_artifact(__file__)

    cm=confusion_matrix(y_test,y_pred)
    sns.heatmap(cm,annot=True,fmt='.2f')
    plt.savefig('cm.png')

    mlflow.set_tag('author','Jay Kanakia')
    mlflow.set_tag('experimet category','sample')
