import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
# Load dataset
df = pd.read_csv("HR_comma_sep.csv")
print(df.head())
print(df.info())
# ----- EDA -----
# Salary vs retention
pd.crosstab(df['salary'], df['left']).plot(kind='bar')
plt.title("Salary vs Employee Retention")
plt.xlabel("Salary Level")
plt.ylabel("Number of Employees")
plt.show()
# Department vs retention
pd.crosstab(df['sales'], df['left']).plot(kind='bar')
plt.title("Department vs Employee Retention")
plt.xlabel("Department")
plt.ylabel("Number of Employees")
plt.show()
# ----- Encoding categorical variables -----
le = LabelEncoder()
df['sales'] = le.fit_transform(df['sales'])
salary_map = {'low':0,'medium':1,'high':2}
df['salary'] = df['salary'].map(salary_map)
# ----- Features and Target -----
X = df[['satisfaction_level','last_evaluation','number_project',
        'average_montly_hours','time_spend_company',
        'Work_accident','promotion_last_5years','sales','salary']]
y = df['left']
# ----- Train Test Split -----
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
# ----- Logistic Regression -----
model = LogisticRegression(max_iter=1000)
model.fit(X_train,y_train)
# Prediction
y_pred = model.predict(X_test)
# Accuracy
accuracy = accuracy_score(y_test,y_pred)
print("Model Accuracy:",accuracy)