# importing pandas
import pandas as pd

# mounting google drive (because dataset is saved there)


# reading csv file
df = pd.read_csv("salaries.csv")

# checking first 5 rows to see data
df.head()

# separating input features and target column
inputs = df.drop('salary_more_then_100k', axis='columns')
target = df['salary_more_then_100k']

# machine learning model only works with numbers
# so we convert text into numbers using LabelEncoder
from sklearn.preprocessing import LabelEncoder

# creating label encoder objects
le_company = LabelEncoder()
le_job = LabelEncoder()
le_degree = LabelEncoder()

# creating new encoded columns
inputs['company_n'] = le_company.fit_transform(inputs['company'])
inputs['job_n'] = le_job.fit_transform(inputs['job'])
inputs['degree_n'] = le_degree.fit_transform(inputs['degree'])

# dropping original text columns
inputs_n = inputs.drop(['company','job','degree'], axis='columns')

# importing decision tree classifier
from sklearn import tree

# creating model object
model = tree.DecisionTreeClassifier()

# training model
model.fit(inputs_n, target)

# checking accuracy of model
score=model.score(inputs_n, target)
print(score)
# prediction 1:
# Is salary of Google, Computer Engineer, Bachelors degree > 100k?
print("salary: ")
print(model.predict(pd.DataFrame([[2,1,0]], columns=['company_n','job_n','degree_n'])))
print(df.shape)


