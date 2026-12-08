import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# load the dataset
st.title("Simple Linear Regression - Salary prediction")
st.header("Step 1: Load and display the dataset")
uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

if uploaded_file is not None:
       data = pd.read_csv(uploaded_file)
       st.dataframe(data)

    #visulalization of the dataset
st.header("Step 2: Visualize  Salary vs Experience")
fig, ax = plt.subplots()
ax.scatter(data['YearsExperience'], data['Salary'], color='blue')
ax.set_xlabel('Years of Experience')
ax.set_ylabel('Salary')
ax.set_title('Scatter plot')
st.pyplot(fig)

#train test split
st.header("Step 3: Train linear regression model")
x = data[['YearsExperience']]
y = data['Salary']

# step 4 slpit the dataset into training and testing sets

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

#step 5 train the model
regressor = LinearRegression()
regressor.fit(x_train, y_train)
st.write("Model trained successfully!")

#step 6: visualize the regression line

st.header("Step 4: Visualize the regression line")
st.header("Step 2: Visualize  Salary vs Experience")
fig2, ax2 = plt.subplots()
ax2.scatter(x, y, color='blue', label='Actual data')
ax2.plot(x, regressor.predict(x), color='red', label='Regression line')
ax2.set_xlabel('Years of Experience')
ax2.set_ylabel('Salary')
ax2.set_title('Linear Regression')
ax2.legend()
st.pyplot(fig2)

#step 7: make predictions
st.header("Step 7: Make predictions")
experience = st.number_input("Enter years of experience to predict salary:", min_value=0.0, step=0.1)
if st.button("Predict Salary"):
    predicted_salary = regressor.predict([[experience]])
    st.success(f"Predicted Salary for {experience} years of experience is: {predicted_salary[0]:.2f}")
