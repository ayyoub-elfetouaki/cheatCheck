import streamlit as st
import numpy as np
import joblib

# App layout configuration
st.set_page_config(page_title="Aimbot Detector", layout="centered")

# Cache the pipeline loading so it runs efficiently
@st.cache_resource
def load_pipeline():
    return joblib.load('aimbot_pipeline.pkl')

pipeline = load_pipeline()
scaler = pipeline['scaler']
pca = pipeline['pca']
clf = pipeline['clf']

st.title("🛡️ Aimbot / Cheater Detector")
st.write("Upload a mouse movement `.npy` file (must contain exactly 28,800 features).")

uploaded_file = st.file_uploader("Choose a .npy file", type="npy")

if uploaded_file is not None:
    try:
        # Load the uploaded numpy array
        data = np.load(uploaded_file)

        # Verify shape
        if data.size != 28800:
            st.error(f"Invalid file shape/size. Expected 28800 values, got {data.size}.")
        else:
            # Reshape to (1, 28800) for a single sample
            data_reshaped = data.reshape(1, -1)

            # Apply scaler and pca transformations
            data_scaled = scaler.transform(data_reshaped)
            data_pca = pca.transform(data_scaled)

            # Predict using Random Forest
            pred = clf.predict(data_pca)[0]
            proba = clf.predict_proba(data_pca)[0]

            cheater_prob = proba[1]

            # Display verdict
            st.markdown("---")
            st.subheader("Verdict:")
            if pred == 1:
                st.error(f"🚨 **CHEATER (Aimbot)** detected!")
            else:
                st.success(f"✅ **LEGIT PLAYER**.")

            # Display confidence metric and progress bar
            st.write(f"**Confidence of being a cheater:** {cheater_prob * 100:.2f}%")
            st.progress(float(cheater_prob))

    except Exception as e:
        st.error(f"Error processing file: {e}")
