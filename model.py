import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
import joblib as jbl
data=pd.read_csv('Cancer_Data.csv')
# print(data)
data=data.drop(columns=['id', 'Unnamed: 32'])
# print(data)
le=LabelEncoder()
data['diagnosis']=le.fit_transform(data['diagnosis'])
# print(data)
# print(data.info())
lgs_model = LogisticRegression()
# print(data)
X=data.iloc[:,1:]
y=data['diagnosis']
# print(X)
# print(y)
lgs_model.fit(X,y)
jbl.dump(lgs_model,'CanModel.pkl')
print('Model successfully loaded to CanModel.pkl')
print(data)