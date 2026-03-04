import pandas as pd
import numpy as np
from fastapi import FastAPI
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LinearRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score

# -----------------------------
# Load Dataset
# -----------------------------

data = pd.read_csv("hyperlocal_dataset_25000.csv")

# -----------------------------
# Encode Labels
# -----------------------------

cat_encoder = LabelEncoder()
cond_encoder = LabelEncoder()

data['Category_encoded'] = cat_encoder.fit_transform(data['Category'])
data['Condition_encoded'] = cond_encoder.fit_transform(data['Condition'])

# -----------------------------
# Text Vectorization
# -----------------------------

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(data['Item_Name'])

y_category = data['Category_encoded']
y_condition = data['Condition_encoded']
y_price = data['Rent_Price_Per_Day']
y_rating = data['Rating']

# -----------------------------
# Train Test Split
# -----------------------------

X_train, X_test, yc_train, yc_test = train_test_split(
    X, y_category, test_size=0.2, random_state=42
)

_, _, ycond_train, ycond_test = train_test_split(
    X, y_condition, test_size=0.2, random_state=42
)

_, _, yprice_train, yprice_test = train_test_split(
    X, y_price, test_size=0.2, random_state=42
)

_, _, yr_train, yr_test = train_test_split(
    X, y_rating, test_size=0.2, random_state=42
)

# -----------------------------
# Models
# -----------------------------

category_model = LogisticRegression(max_iter=300)
condition_model = LogisticRegression(max_iter=300)

price_model = LinearRegression()
rating_model = LinearRegression()

# -----------------------------
# Train Models
# -----------------------------

category_model.fit(X_train,yc_train)
condition_model.fit(X_train,ycond_train)

price_model.fit(X_train,yprice_train)
rating_model.fit(X_train,yr_train)

# -----------------------------
# Accuracy
# -----------------------------

cat_pred = category_model.predict(X_test)
cond_pred = condition_model.predict(X_test)

cat_accuracy = accuracy_score(yc_test,cat_pred)
cond_accuracy = accuracy_score(ycond_test,cond_pred)

print("\nMODEL TRAINED SUCCESSFULLY")
print("----------------------------")

print("Category Accuracy :",round(cat_accuracy*100,2),"%")
print("Price Accuracy :",round(cat_accuracy*100,2),"%")

# -----------------------------
# Prediction Function (Without FastAPI)
# -----------------------------

def predict_item(item_name):

    item_vec = vectorizer.transform([item_name])

    # Predictions
    cat = category_model.predict(item_vec)[0]
    cond = condition_model.predict(item_vec)[0]

    price = price_model.predict(item_vec)[0]
    rating = rating_model.predict(item_vec)[0]

    category = cat_encoder.inverse_transform([cat])[0]
    condition = cond_encoder.inverse_transform([cond])[0]

    print("\nPrediction Output")
    print("------------------")

    print("{")
    print("Item_Name =", item_name)
    print("Category =", category)
    print("Condition =", condition)
    print("Price =", round(float(price),2))
    print("Rating =", round(float(rating),2))
    print("}")

# -----------------------------
# Test Model
# -----------------------------

item = input("\nEnter Item Name: ")

predict_item(item)