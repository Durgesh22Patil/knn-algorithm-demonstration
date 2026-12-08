
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st


# STEP 1: LOAD DATASET


st.title("Mall Customer Analysis")

data = pd.read_csv("Mall_Customers.csv")

# Remove extra spaces from column names
data.columns = data.columns.str.strip()

# Rename columns
data.rename(columns={
    'Annual Income (k$)': 'Annual Income',
    'Spending Score (1-100)': 'Spending Score'
}, inplace=True)

# Check required columns
required_columns = [
    'CustomerID',
    'Genre',
    'Age',
    'Annual Income',
    'Spending Score'
]

missing_columns = [
    col for col in required_columns if col not in data.columns
]

if missing_columns:
    st.error(f"Missing columns: {missing_columns}")
    st.write("Available columns:", data.columns.tolist())
    st.stop()


# STEP 2: DISPLAY DATASET


st.header("Dataset")

st.dataframe(data)

st.write("Dataset Shape:", data.shape)

# STEP 3: PANDAS OPERATIONS


st.header("Pandas Operations")

st.subheader("First 5 Records")
st.dataframe(data.head())

st.subheader("Last 5 Records")
st.dataframe(data.tail())

st.subheader("Statistical Summary")
st.dataframe(data.describe())

st.subheader("Dataset Information")
st.write("Number of Rows:", data.shape[0])
st.write("Number of Columns:", data.shape[1])

st.subheader("Missing Values")
st.write(data.isnull().sum())

st.subheader("Customers Above Age 30")
st.dataframe(data[data['Age'] > 30])

st.subheader("Female Customers")
st.dataframe(data[data['Genre'] == 'Female'])

st.subheader("Male Customers")
st.dataframe(data[data['Genre'] == 'Male'])


# STEP 4: NUMPY OPERATIONS


st.header("NumPy Operations")

age = data['Age'].to_numpy()
income = data['Annual Income'].to_numpy()
spending = data['Spending Score'].to_numpy()

st.subheader("Age Analysis")

st.write("Maximum Age:", np.max(age))
st.write("Minimum Age:", np.min(age))
st.write("Average Age:", np.mean(age))
st.write("Standard Deviation:", np.std(age))

st.subheader("Annual Income Analysis")

st.write("Maximum Income:", np.max(income))
st.write("Minimum Income:", np.min(income))
st.write("Average Income:", np.mean(income))
st.write("Standard Deviation:", np.std(income))

st.subheader("Spending Score Analysis")

st.write("Maximum Spending:", np.max(spending))
st.write("Minimum Spending:", np.min(spending))
st.write("Average Spending:", np.mean(spending))


# STEP 5: DATA VISUALIZATION


st.header("Data Visualization")

# Scatter Plot: Age vs Annual Income

st.subheader("Age vs Annual Income")

fig1, ax1 = plt.subplots(figsize=(8, 5))

ax1.scatter(age, income)

ax1.set_xlabel("Age")
ax1.set_ylabel("Annual Income (k$)")
ax1.set_title("Age vs Annual Income")

ax1.grid(True)

st.pyplot(fig1)
plt.close(fig1)

# Histogram: Age Distribution

st.subheader("Age Distribution")

fig2, ax2 = plt.subplots(figsize=(8, 5))

ax2.hist(age, bins=10)

ax2.set_xlabel("Age")
ax2.set_ylabel("Number of Customers")
ax2.set_title("Age Distribution")

ax2.grid(True)

st.pyplot(fig2)
plt.close(fig2)

# Histogram: Annual Income Distribution

st.subheader("Annual Income Distribution")

fig3, ax3 = plt.subplots(figsize=(8, 5))

ax3.hist(income, bins=10)

ax3.set_xlabel("Annual Income (k$)")
ax3.set_ylabel("Number of Customers")
ax3.set_title("Annual Income Distribution")

ax3.grid(True)

st.pyplot(fig3)
plt.close(fig3)

# Scatter Plot: Income vs Spending Score

st.subheader("Annual Income vs Spending Score")

fig4, ax4 = plt.subplots(figsize=(8, 5))

ax4.scatter(income, spending)

ax4.set_xlabel("Annual Income (k$)")
ax4.set_ylabel("Spending Score")
ax4.set_title("Income vs Spending Score")

ax4.grid(True)

st.pyplot(fig4)
plt.close(fig4)



# STEP 6: CORRELATION HEATMAP


st.header("Correlation Heatmap")

# Calculate correlation
correlation = data[
    ['Age', 'Annual Income', 'Spending Score']
].corr()

# Create heatmap
fig6, ax6 = plt.subplots(figsize=(8, 6))

heatmap = ax6.imshow(
    correlation,
    cmap='coolwarm',
    vmin=-1,
    vmax=1
)

# Set labels
ax6.set_xticks(range(len(correlation.columns)))
ax6.set_yticks(range(len(correlation.columns)))

ax6.set_xticklabels(correlation.columns)
ax6.set_yticklabels(correlation.columns)

# Display correlation values
for i in range(len(correlation.columns)):
    for j in range(len(correlation.columns)):
        ax6.text(
            j, i,
            f"{correlation.iloc[i, j]:.2f}",
            ha='center',
            va='center',
            color='black',
            fontsize=12
        )

ax6.set_title("Mall Customer Correlation Heatmap")

# Add color bar
fig6.colorbar(heatmap, ax=ax6)

plt.tight_layout()

# Display in Streamlit
st.pyplot(fig6)

plt.close(fig6)


# STEP 7: FINAL MESSAGE


st.success("Mall Customer Data Analysis Completed Successfully!")
