import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
df = pd.read_csv("hiring.csv")
# Rename columns
df.columns = ['experience','test_score','interview_score','salary']
# Convert experience words to numbers
df['experience'] = df['experience'].replace({
    'two':2,'three':3,'five':5,'seven':7,'ten':10,'eleven':11
})
# Fill missing values
df['experience'] = df['experience'].fillna(df['experience'].median())
df['test_score'] = df['test_score'].fillna(df['test_score'].median())
# Features and target
X = df[['experience','test_score','interview_score']]
y = df['salary']
model = LinearRegression()
model.fit(X,y)
# Predictions
a = model.predict([[2,9,6]])
b = model.predict([[12,10,10]])
print("Salary A:", a[0])
print("Salary B:", b[0])