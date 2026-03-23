import pickle
import pandas as pd
import streamlit as st


# =========================
# LOAD TRAINED MODEL
# =========================
with open("winequality_model.pkl", "rb") as file:
    model = pickle.load(file)


# =========================
# PREDICTION FUNCTION
# =========================
def predict_wine_quality(alcohol, sulphates, volatile_acidity,
                         density, total_sulfur_dioxide,):

    # Create input DataFrame in EXACT order expected by model
    input_df = pd.DataFrame(
        [[
            alcohol,
            sulphates,
            volatile_acidity,
            density,
            total_sulfur_dioxide
        ]],
        columns=model.feature_names_in_
    )

    prediction = model.predict(input_df)
    return prediction[0]


# =========================
# STREAMLIT UI
# =========================
def main():
    st.title("🍷 Wine Quality Prediction App")

    st.markdown("""
    <div style="background-color:tomato;padding:10px">
        <h2 style="color:white;text-align:center;">Wine Quality ML App</h2>
    </div>
    """, unsafe_allow_html=True)

    alcohol = st.text_input("Alcohol")
    sulphates = st.text_input("Sulphates")
    volatile_acidity = st.text_input("Volatile Acidity")
    density = st.text_input("Density")
    total_sulfur_dioxide = st.text_input("Total Sulfur Dioxide")


    if st.button("Predict"):
        try:
            result = predict_wine_quality(
                float(alcohol),
                float(sulphates),
                float(volatile_acidity),
                float(density),
                float(total_sulfur_dioxide),
            )
            st.success(f"Predicted Wine Quality: {result}")
        except ValueError:
            st.error("Please enter valid numeric values")

    if st.button("About"):
        st.info("This app predicts red wine quality using a Machine Learning model.")


if __name__ == "__main__":
    main()
