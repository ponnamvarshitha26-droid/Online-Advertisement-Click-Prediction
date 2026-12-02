
import streamlit as st
import pandas as pd
import pickle

# Load Machine Learning Model
with open("final_random_forest_model.pkl", "rb") as f:
    model = pickle.load(f)

# Load Scaler
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Load Feature Columns
with open("feature_columns.pkl", "rb") as f:
    feature_columns = pickle.load(f)

# Load Dataset
df = pd.read_csv("Ad click data.csv")

# Page Configuration
st.set_page_config(
    page_title="Advertisement Click Prediction",
    page_icon="📊",
    layout="centered"
)

# Title
st.title("📊 Online Advertisement Click Prediction")
st.write("Machine Learning Based Prediction System")

st.divider()

st.header("Enter User Details")

# Numerical Inputs
time_spent = st.number_input("Time Spent", min_value=0.0, value=50.0)
age = st.number_input("Age", min_value=1, max_value=100, value=25)
avg_income = st.number_input("Average Income", min_value=0.0, value=50000.0)
internet_usage = st.number_input("Internet Usage", min_value=0.0, value=100.0)

# Categorical Inputs
categorical_columns = [
    "Ad_Topic",
    "Country_Name",
    "City_code",
    "Male",
    "Time_Period",
    "Weekday",
    "Month"
]

user_data = {
    "Time_Spent": time_spent,
    "Age": age,
    "Avg_Income": avg_income,
    "Internet_Usage": internet_usage
}

for col in categorical_columns:
    options = sorted(df[col].dropna().unique().tolist(), key=str)
    user_data[col] = st.selectbox(col.replace("_", " "), options)

st.divider()

# Prediction
if st.button("Predict Advertisement Click"):

    input_df = pd.DataFrame([user_data])

    input_df = pd.get_dummies(
        input_df,
        columns=categorical_columns,
        drop_first=True,
        dtype=int
    )

    input_df = input_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)

    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.success("User is likely to CLICK the advertisement!")
    else:
        st.warning("User is NOT likely to CLICK the advertisement!")

st.caption("Developed using Random Forest Algorithm")

