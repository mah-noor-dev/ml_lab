import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

dataset=pd.read_csv("diabetes.csv")
dataset=dataset.iloc[1:]
dataset.head()
# print(dataset.head())
feature_cols=['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction','Age']
print(dataset.columns)
dataset.columns=dataset.columns.str.strip()
x=dataset[feature_cols]
y=dataset['Outcome']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.3,random_state=1)
model=DecisionTreeClassifier()
model=model.fit(x_train,y_train)

y_pred=model.predict(x_test)
# print("Accuracy:",metrics.accuracy_score(y_test,y_pred)
#       )
plt.figure(figsize=(80,40))
plot_tree(model,feature_names=feature_cols,class_names=['0','1'],filled=True,rounded=True)
plt.show()
model=DecisionTreeClassifier(criterion="entropy",max_depth=3)
model=model.fit(x_train,y_train)
y_pred=model.predict(x_test)
print("Accuracy:",metrics.accuracy_score(y_test,y_pred)
      )