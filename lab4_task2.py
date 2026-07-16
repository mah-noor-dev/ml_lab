# importing libraries
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
# loading dataset
df = pd.read_csv("car.csv", header=None)
# assigning column names manually
df.columns = ['buying','maint','doors','persons','lug_boot','safety','class']
# checking first rows
df.head()
# converting all categorical columns into numbers
le = LabelEncoder()
for column in df.columns:
    df[column] = le.fit_transform(df[column])
# separating inputs and target
inputs = df.drop('class', axis='columns')
target = df['class']
# splitting dataset
X_train, X_test, y_train, y_test = train_test_split(inputs, target, test_size=0.2)
# creating decision tree model
model = DecisionTreeClassifier()
# training model
model.fit(X_train, y_train)
# checking accuracy
print("car : ")
score = model.score(X_test, y_test)
print("Model Accuracy:", score)
print(df.shape)