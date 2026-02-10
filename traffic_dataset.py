import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
df = pd.read_csv(r"H:\traffic_dataset\delhi_traffic_features.csv")

print("Dataset Loaded Successfully!")
print(df.head())
print("\nDataset Info:")
print(df.info())

df.drop(columns=["Trip_ID"], inplace=True)

print("\nMissing Values:")
print(df.isnull().sum())
df = pd.get_dummies(df, drop_first=True)

print("\nAfter Encoding Columns:")
print(df.columns)

X = df.drop("average_speed_kmph", axis=1)
y = df["average_speed_kmph"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

print("\nTraining Completed Successfully!")
