import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load dataset
train = pd.read_csv("train.csv")

# Cleaning
train = train.drop(["PoolQC", "Fence", "MiscFeature", "Alley"], axis=1)

train = train.fillna(train.mean(numeric_only=True))

for column in train.select_dtypes(include='object'):
    train[column] = train[column].fillna(train[column].mode()[0])

# Convert text into numbers
train = pd.get_dummies(train)

# Features and target
X = train.drop("SalePrice", axis=1)
y = train["SalePrice"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()

model.fit(X_train, y_train)

print("Model Trained Successfully")
predictions = model.predict(X_test)

print(predictions[:5])
from sklearn.metrics import r2_score

score = r2_score(y_test, predictions)

print("Accuracy:", score)