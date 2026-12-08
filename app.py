import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Interactive ML Predictor", layout="centered")

st.title("Interactive ML Classification App")
st.write("Neeche diye gaye sliders adjust karke live prediction dekhein.")

# Model load aur cache karein
@st.cache_resource
def load_artifact(path: str):
    if not os.path.exists(path):
        return None
    try:
        return joblib.load(path)
    except Exception:
        return None

artifact = load_artifact("model.joblib")

# Error handling agar model missing ho
if artifact is None:
    st.error("⚠️ Model file (`model.joblib`) nahi mili ya corrupt hai. Kripya file check karein.")
    st.stop()

model = artifact["model"]
feature_names = artifact["features"]
class_names = artifact["classes"]

# User input widgets
st.subheader("Input Features")

col1, col2 = st.columns(2)
with col1:
    sepal_length = st.slider("Sepal length (cm)", min_value=4.0, max_value=8.0, value=5.8, step=0.1)
    sepal_width = st.slider("Sepal width (cm)", min_value=2.0, max_value=4.5, value=3.0, step=0.1)

with col2:
    petal_length = st.slider("Petal length (cm)", min_value=1.0, max_value=7.0, value=4.3, step=0.1)
    petal_width = st.slider("Petal width (cm)", min_value=0.1, max_value=2.5, value=1.3, step=0.1)

display_mode = st.radio("Probability format chunein:", ["Percentage (%)", "Decimal (0-1)"], horizontal=True)

# Prediction button
if st.button("Predict Class", type="primary"):
    try:
        input_data = pd.DataFrame(
            [[sepal_length, sepal_width, petal_length, petal_width]],
            columns=feature_names
        )

        if input_data.isnull().any().any():
            st.warning("Kripya sabhi inputs ke liye sahi numerical values dein.")
            st.stop()

        probs = model.predict_proba(input_data)[0]
        pred_idx = probs.argmax()
        pred_label = class_names[pred_idx].capitalize()
        confidence = probs[pred_idx]

        st.divider()
        st.subheader("Prediction Result")

        formatted_conf = f"{confidence * 100:.1f}%" if display_mode == "Percentage (%)" else f"{confidence:.3f}"
        st.metric(label="Predicted Species", value=pred_label, delta=f"{formatted_conf} confidence")

        prob_df = pd.DataFrame({
            "Class": [c.capitalize() for c in class_names],
            "Probability": probs
        })
        st.bar_chart(prob_df.set_index("Class"))

    except Exception as e:
        st.error(f"Invalid input ki wajah se prediction fail ho gaya: {e}")

# Model explanation caption
st.divider()
st.caption(
    "**About this model:** Yeh ek Random Forest Classifier hai jo classic Iris flower dataset "
    "(150 samples, 3 species) par train kiya gaya hai. Yeh sirf educational example ke liye hai."
)
