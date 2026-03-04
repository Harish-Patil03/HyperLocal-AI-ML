import pandas as pd
import joblib
from fastapi import FastAPI
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score
from pydantic import BaseModel
# ------------------------------
# Load Dataset
# ------------------------------
data = pd.read_csv("hyperlocal_dataset_25000.csv")

# ------------------------------
# Encoding
# ------------------------------
cat_encoder = LabelEncoder()
data["Category_encoded"] = cat_encoder.fit_transform(data["Category"])

# ------------------------------
# Text Vectorization
# ------------------------------
vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(data["Item_Name"])

y_category = data["Category_encoded"]
y_price = data["Rent_Price_Per_Day"]

# ------------------------------
# Train Test Split
# ------------------------------
X_train, X_test, ycat_train, ycat_test, yprice_train, yprice_test = train_test_split(
    X,
    y_category,
    y_price,
    test_size=0.2,
    random_state=42
)

# ------------------------------
# Models (as per PPT)
# ------------------------------
category_model = RandomForestClassifier(n_estimators=150)
price_model = RandomForestRegressor(n_estimators=150)

# ------------------------------
# Train Models
# ------------------------------
category_model.fit(X_train, ycat_train)
price_model.fit(X_train, yprice_train)

# ------------------------------
# Evaluate Model
# ------------------------------
cat_pred = category_model.predict(X_test)

cat_accuracy = accuracy_score(ycat_test, cat_pred)

print("\nMODEL TRAINED SUCCESSFULLY")
print("--------------------------")
print("Category Accuracy:", round(cat_accuracy * 100, 2), "%")

# ------------------------------
# Save Models
# ------------------------------
joblib.dump(category_model, "category_model.pkl")
joblib.dump(price_model, "price_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
joblib.dump(cat_encoder, "cat_encoder.pkl")

# ------------------------------
# Load Models
# ------------------------------
category_model = joblib.load("category_model.pkl")
price_model = joblib.load("price_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
cat_encoder = joblib.load("cat_encoder.pkl")

# ------------------------------
# Prediction Function
# ------------------------------
def predict_item(item_name):

    item_vec = vectorizer.transform([item_name])

    category_encoded = category_model.predict(item_vec)[0]
    price = price_model.predict(item_vec)[0]

    category = cat_encoder.inverse_transform([category_encoded])[0]

    return {
        "category": category,
        "price": round(float(price),2)
    }

# ------------------------------
# FastAPI
# ------------------------------
app = FastAPI()

class ItemRequest(BaseModel):
    item_name: str

@app.post("/predict")
def ai_predict(request: ItemRequest):

    result = predict_item(request.item_name)

    return result