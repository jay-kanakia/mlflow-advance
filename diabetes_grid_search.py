import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV,train_test_split
from sklearn.ensemble import RandomForestClassifier

df=pd.read_csv('https://raw.githubusercontent.com/jay-kanakia/Deep-Learning-CampusX/refs/heads/main/Datasets/diabetes.csv')

X=df.iloc[:,:-1].values
y=df.iloc[:,-1].values

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

ss=StandardScaler()
X_train=ss.fit_transform(X_train)
X_test=ss.transform(X_test)

rfc=RandomForestClassifier()

param_grid={
    'n_estimators':[100,125,150],
    'max_depth':[None,10,15]
}

serach=GridSearchCV(estimator=rfc,n_jobs=-1,cv=5,verbose=2,param_grid=param_grid)
serach.fit(X_train,y_train)

estimator=serach.best_estimator_
score=serach.best_score_

print('best paramters are',estimator)
print('best score is',score)