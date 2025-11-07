import sys
try:
    import streamlit as st
except ImportError:
    sys.stderr.write("Error: 'streamlit' is not installed. Install it with: python -m pip install streamlit\n")
    raise

import pickle
import numpy as np
import pandas as pd
from pathlib import Path

# app.py
# Streamlit app to load a pickled linear regression model and run predictions locally.
# Run: streamlit run app.py


st.title("Linear Regression Predictor")

# locate model next to this file
model_path = Path(__file__).resolve().parent / "linear_regression_model.pkl"

model = None
if not model_path.exists():
    st.error(f"Model file not found at: {model_path}")
    st.write("Place 'linear_regression_model.pkl' in the same folder as this app.")
else:
    try:
        with open(model_path, "rb") as f:
            raw = pickle.load(f)

        # If the loaded object itself has predict, use it directly
        if hasattr(raw, "predict"):
            model = raw
            st.success(f"Loaded model: {type(model).__name__}")
        # If a dict was stored, try to find a value that has a predict method
        elif isinstance(raw, dict):
            candidate = None
            key_name = None
            # try common keys first
            for key in ("model", "estimator", "pipeline"):
                if key in raw and hasattr(raw[key], "predict"):
                    candidate = raw[key]
                    key_name = key
                    break
            # fallback: find any value with predict
            if candidate is None:
                for k, v in raw.items():
                    if hasattr(v, "predict"):
                        candidate = v
                        key_name = k
                        break
            if candidate is not None:
                model = candidate
                st.success(f"Loaded model from dict (key: {key_name}): {type(model).__name__}")
            else:
                raise ValueError("Pickle contains a dict but no object with a 'predict' method was found.")
        else:
            raise ValueError("Pickle does not contain an object with a 'predict' method.")

    except Exception as e:
        st.error(f"Failed to load model: {e}")

st.markdown("### Predict from a single row (comma-separated features)")
input_text = st.text_input("Enter numeric features separated by commas", "1.0, 2.0, 3.0")
predict_btn = st.button("Predict single row")

if model is not None and predict_btn:
    try:
        features = [float(x.strip()) for x in input_text.split(",") if x.strip() != ""]
        X = np.array(features).reshape(1, -1)
        pred = model.predict(X)
        st.success(f"Prediction: {pred.tolist()}")
        # also print to terminal so you see it in the terminal where you ran `streamlit run`
        print("Prediction (single row):", pred.tolist())
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        print("Prediction failed:", e)

st.markdown("---")
st.markdown("### Or upload a CSV to predict on multiple rows")
uploaded = st.file_uploader("Upload CSV", type=["csv"])
if model is not None and uploaded is not None:
    try:
        df = pd.read_csv(uploaded)
        st.write("Preview of uploaded data:", df.head())
        # try to predict directly on dataframe
        preds = model.predict(df)
        result = pd.DataFrame({"prediction": preds})
        st.write("Predictions:", result)
        print("Predictions (from CSV):")
        print(result.to_csv(index=False))
    except Exception as e:
        st.error(f"Batch prediction failed: {e}")
        print("Batch prediction failed:", e)

st.markdown("---")
st.caption("Notes: The app assumes the pickled model accepts numeric arrays or a DataFrame. "
           "If your model expects specific column names or preprocessing, provide matching input (CSV recommended).")