import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from  sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

data = pd.read_csv("weather_forecast_data.csv")
df = pd.DataFrame(data)

le = LabelEncoder()
df["Rain"] = le.fit_transform(df["Rain"])

x = df[["Temperature","Humidity","Wind_Speed","Cloud_Cover","Pressure"]]
y = df["Rain"]

x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.2, random_state=42)

model = DecisionTreeClassifier()
model.fit(x_train.values,y_train.values)

predict  = model.predict(x_test)
acc = accuracy_score(y_test, predict)
print(acc)

# predict  = model.predict([[23.62207957,74.36775792,	7.050550633,67.25528206,982.6320127]])
# print(predict)
