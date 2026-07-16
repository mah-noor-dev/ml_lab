# importing libraries
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
# loading dataset
df = pd.read_csv("train.csv")
# checking data
df.head()
# selecting useful columns oly
# we are dropping unnecessary columns
df = df[['Pclass','Sex','Age','Fare','Survived']]
# handlg missing values in Age
df['Age'] = df['Age'].fillna(df['Age'].mean())
# converting text column (Sex) into numbers
le = LabelEncoder()
df['Sex_n'] = le.fit_transform(df['Sex'])
# dropping original sex column
df = df.drop('Sex', axis='columns')
# separating input and target
inputs = df.drop('Survived', axis='columns')
target = df['Survived']
# splitting dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(inputs, target, test_size=0.2)
# creating decision tree model
model = DecisionTreeClassifier()
# training model
model.fit(X_train, y_train)
# checking accuracy
print("titanic: ")
score = model.score(X_test, y_test)
print("Model Accuracy:", score)
print(df.shape)