import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# load the dataset
st.title("Simple Polynomial Regression - car reselling price prediction")
st.header("Step 1: Load and display the dataset")
uploaded_file = st.file_uploader("Choose a CSV file", type="csv")


if uploaded_file is not None:
       data = pd.read_csv(uploaded_file)
       st.dataframe(data)



    #visulalization of the dataset
st.header("Step 2: Visualize  car age  vs reselling price")
fig, ax = plt.subplots()
ax.scatter(data['Car_Age_Years'], data['Resale_Price_Lakhs'], color='blue')
ax.set_xlabel('Car Age')
ax.set_ylabel('Reselling Price')
ax.set_title('Scatter plot')
st.pyplot(fig)


#train test split
st.header("Step 3: Train polynomial regression model")
x = data[['Car_Age_Years']]
y = data['Resale_Price_Lakhs']

# step 4 slpit the dataset into training and testing sets

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

#step 5 train the model
from sklearn.preprocessing import PolynomialFeatures
poly_reg = PolynomialFeatures(degree = 4)
x_poly = poly_reg.fit_transform(x)
regressor = LinearRegression()
regressor.fit(x_poly, y)
st.write("Model trained successfully!")



st.header("Step 4: Visualize the polynomial regression line")
st.header("Step 2: Visualize  car age  vs reselling price")
fig2, ax2 = plt.subplots()
ax2.scatter(x, y, color='blue', label='Actual data')
ax2.plot(x, regressor.predict(poly_reg.fit_transform(x)), color='red', label='Polynomial Regression line')
ax2.set_xlabel('Car Age')
ax2.set_ylabel('Reselling Price')
ax2.set_title('Polynomial Regression')
ax2.legend()
st.pyplot(fig2)

# step 7: make predictions
st.header("Step 7: Make predictions")
car_age = st.number_input("Enter car age to predict reselling price:", min_value=0.0, step=0.1)
if st.button("Predict Reselling Price"):
    predicted_price = regressor.predict(poly_reg.fit_transform([[car_age]]))
    st.success(f"Predicted Reselling Price for {car_age} years of car age is: {predicted_price[0]:.2f} lakhs")      
