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

mlflow.set_experiment('iris_rf')
with mlflow.start_run():

    rfc=RandomForestClassifier(n_estimators=n_estimators,max_depth=max_depth)
    rfc.fit(X_train,y_train)
    y_pred=rfc.predict(X_test)

    mlflow.log_metric('accuracy_score',accuracy_score(y_test,y_pred))
    mlflow.log_metric('recall_score',recall_score(y_test,y_pred,average='weighted'))
    mlflow.log_metric('precison_score',precision_score(y_test,y_pred,average='weighted'))
    mlflow.log_metric('f1_score',f1_score(y_test,y_pred,average='weighted'))

    mlflow.log_param('n_estimators',n_estimators)
    mlflow.log_param('max_depth',max_depth)

    mlflow.log_artifact(__file__)
    mlflow.sklearn.log_model(rfc,'Random Forest')

    cm=confusion_matrix(y_test,y_pred)
    sns.heatmap(cm,annot=True,fmt='.2f')
    plt.savefig('cm.png')

    mlflow.log_artifact('cm.png')

    mlflow.set_tag('author','Jay Kanakia')
    mlflow.set_tag('experimet category','sample')

    train_df=pd.DataFrame(X_train)
    train_df['species']=y_train

    test_df=pd.DataFrame(X_test)
    test_df['species']=y_test

    train_df=mlflow.data.from_pandas(train_df)
    test_df=mlflow.data.from_pandas(test_df)

    mlflow.log_input(train_df,'training')
    mlflow.log_input(test_df,'validation')