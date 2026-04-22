import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris

data=load_iris()
x,y=data.data,data.target

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

n_trees=100

model=RandomForestClassifier(n_estimators=n_trees)
model.fit(x_train,y_train)

score=model.score(x_test,y_test)
print(f"score for {n_trees} is {score:.2%}")

joblib.dump(model,f'{n_trees}.pkl')