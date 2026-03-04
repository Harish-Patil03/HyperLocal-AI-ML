import pandas as pd
import numpy as np
from fastapi import FastAPI
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LinearRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score


# Load Dataset
data = pd.read_csv("hyperlocal_dataset_25000.csv")

# Encoding
cat_encoder = LabelEncoder()
cond_encoder = LabelEncoder()

data['Category_encoded'] = cat_encoder.fit_transform(data['Category'])
data['Condition_encoded'] = cond_encoder.fit_transform(data['Condition'])

# Vectorization
vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(data['Item_Name'])

y_category = data['Category_encoded']
y_condition = data['Condition_encoded']
y_price = data['Rent_Price_Per_Day']
y_rating = data['Rating']

# Train Test Split
X_train, X_test, yc_train, yc_test, ycond_train, ycond_test, yprice_train, yprice_test, yr_train, yr_test = train_test_split(
    X,
    y_category,
    y_condition,
    y_price,
    y_rating,
    test_size=0.2,
    random_state=42
)

# Models
category_model = LogisticRegression(max_iter=300)
condition_model = LogisticRegression(max_iter=300)

price_model = LinearRegression()
rating_model = LinearRegression()

# Training
category_model.fit(X_train,yc_train)
condition_model.fit(X_train,ycond_train)

price_model.fit(X_train,yprice_train)
rating_model.fit(X_train,yr_train)

# Accuracy
cat_pred = category_model.predict(X_test)
cond_pred = condition_model.predict(X_test)

cat_accuracy = accuracy_score(yc_test,cat_pred)
cond_accuracy = accuracy_score(ycond_test,cond_pred)

print("\nMODEL TRAINED SUCCESSFULLY")
print("----------------------------")
print("Category Accuracy :",round(cat_accuracy*100,2),"%")


# Prediction Function
def predict_item(item_name):

    item_vec = vectorizer.transform([item_name])

    cat = category_model.predict(item_vec)[0]
    cond = condition_model.predict(item_vec)[0]

    price = price_model.predict(item_vec)[0]
    rating = rating_model.predict(item_vec)[0]

    category = cat_encoder.inverse_transform([cat])[0]
    condition = cond_encoder.inverse_transform([cond])[0]

    return {
        "item_name": item_name,
        "category": category,
        "condition": condition,
        "price": round(float(price),2),
        "rating": round(float(rating),2)
    }


# FastAPI
app = FastAPI()

@app.get("/")
def home():
    return {"message":"AI Suggest API Running"}


@app.get("/predict/{item_name}")
def ai_predict(item_name):

    result = predict_item(item_name)

    return result
