from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib

from data_preprocessing import load_data, preprocess_data

# Load dataset
df = load_data('../data/train.csv')

# Preprocess
X, y = preprocess_data(df)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = LinearRegression()
model.fit(X_train, y_train)

# Save model
joblib.dump(model, '../models/model.pkl')

print("Model trained and saved successfully!")