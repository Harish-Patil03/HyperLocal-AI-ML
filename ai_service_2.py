import pandas as pd
import numpy as np
import joblib
from fastapi import FastAPI
from pydantic import BaseModel

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, r2_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from scipy.sparse import hstack, csr_matrix

# ------------------------------
# Load Dataset
# ------------------------------
data = pd.read_csv("flipkart_com-ecommerce_sample.csv")

# ------------------------------
# Select Required Columns
# ------------------------------
data = data[["product_name","product_category_tree","retail_price"]]

# Rename columns
data.columns = ["Item_Name","Category","Rent_Price_Per_Day"]

# ------------------------------
# Clean Category Column
# ------------------------------
data["Category"] = data["Category"].astype(str)
data["Category"] = data["Category"].str.split(">>").str[0]

# ------------------------------
# Remove missing values
# ------------------------------
data = data.dropna()

# ------------------------------
# Convert retail price to rental price
# ------------------------------
data["Rent_Price_Per_Day"] = data["Rent_Price_Per_Day"] * 0.02

# ------------------------------
# Create Condition Column
# ------------------------------
conditions = ["New","Excellent","Good","Fair"]
data["Condition"] = np.random.choice(conditions, len(data))

# ------------------------------
# Remove price outliers
# ------------------------------
data = data[data["Rent_Price_Per_Day"] < data["Rent_Price_Per_Day"].quantile(0.95)]
data = data[data["Rent_Price_Per_Day"] > data["Rent_Price_Per_Day"].quantile(0.05)]

# ------------------------------
# Feature Engineering
# ------------------------------
data["name_length"] = data["Item_Name"].apply(len)

# category average price
category_price_map = data.groupby("Category")["Rent_Price_Per_Day"].mean()
data["category_avg_price"] = data["Category"].map(category_price_map)

# ------------------------------
# Encode Category
# ------------------------------
cat_encoder = LabelEncoder()
data["Category_encoded"] = cat_encoder.fit_transform(data["Category"])

# ------------------------------
# TF-IDF Vectorization
# ------------------------------
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1,2),
    stop_words="english"
)

X_text = vectorizer.fit_transform(data["Item_Name"])

# ==========================
# CATEGORY MODEL
# ==========================

y_category = data["Category_encoded"]

X_train_cat, X_test_cat, y_train_cat, y_test_cat = train_test_split(
    X_text,
    y_category,
    test_size=0.2,
    random_state=42
)

category_model = RandomForestClassifier(
    n_estimators=300,
    random_state=42
)

category_model.fit(X_train_cat, y_train_cat)

cat_pred = category_model.predict(X_test_cat)

cat_accuracy = accuracy_score(y_test_cat, cat_pred)

# ==========================
# PRICE MODEL
# ==========================

encoder = OneHotEncoder()

structured_features = encoder.fit_transform(
    data[["Category","Condition"]]
)

extra_features = data[["category_avg_price","name_length"]].values
extra_features = csr_matrix(extra_features)

X_price = hstack((X_text, structured_features, extra_features))

y_price = np.log1p(data["Rent_Price_Per_Day"])

X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
    X_price,
    y_price,
    test_size=0.2,
    random_state=42
)

price_model = RandomForestRegressor(
    n_estimators=600,
    max_depth=30,
    min_samples_split=4,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

price_model.fit(X_train_p, y_train_p)

price_pred = price_model.predict(X_test_p)

price_pred = np.expm1(price_pred)
y_test_actual = np.expm1(y_test_p)

price_r2 = r2_score(y_test_actual, price_pred)

print("\nMODEL TRAINED SUCCESSFULLY")
print("--------------------------")
print("Category Accuracy:", round(cat_accuracy*100,2), "%")
print("Price Model R2 Score:", round(price_r2*100,2), "%")

# ------------------------------
# Save Models
# ------------------------------
joblib.dump(category_model,"category_model.pkl")
joblib.dump(price_model,"price_model.pkl")
joblib.dump(vectorizer,"vectorizer.pkl")
joblib.dump(encoder,"encoder.pkl")
joblib.dump(cat_encoder,"cat_encoder.pkl")
joblib.dump(category_price_map,"category_price_map.pkl")

# ------------------------------
# Load Models
# ------------------------------
category_model = joblib.load("category_model.pkl")
price_model = joblib.load("price_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
encoder = joblib.load("encoder.pkl")
cat_encoder = joblib.load("cat_encoder.pkl")
category_price_map = joblib.load("category_price_map.pkl")

# ------------------------------
# Prediction Function
# ------------------------------
def predict_item(item_name, category, condition):

    text_vec = vectorizer.transform([item_name])

    structured_vec = encoder.transform([[category, condition]])

    avg_price = category_price_map.get(category, np.mean(list(category_price_map.values())))

    name_length = len(item_name)

    extra = csr_matrix([[avg_price, name_length]])

    X_input = hstack((text_vec, structured_vec, extra))

    category_encoded = category_model.predict(text_vec)[0]

    price_log = price_model.predict(X_input)[0]
    price = np.expm1(price_log)

    category_name = cat_encoder.inverse_transform([category_encoded])[0]

    return {
        "category": category_name,
        "price": round(float(price),2)
    }

# ------------------------------
# FastAPI
# ------------------------------
app = FastAPI()

class ItemRequest(BaseModel):
    item_name: str
    category: str
    condition: str

@app.post("/predict")
def ai_predict(request: ItemRequest):

    result = predict_item(
        request.item_name,
        request.category,
        request.condition
    )

    return result