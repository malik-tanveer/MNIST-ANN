import os

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps


st.set_page_config(page_title="MNIST ANN Predictor", layout="centered")

st.markdown(
    """
    <style>
    .block-container { max-width: 560px; padding-top: 2rem; }
    [data-testid="stHeader"] { display: none; }
    h1 { font-size: 2rem !important; text-align: center; }
    .top-result { font-size: 1.1rem; font-weight: 700; margin: .35rem 0; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    folder = os.path.dirname(__file__)
    path = os.path.join(folder, "ANN_MNIST.keras")
    return tf.keras.models.load_model(path)


st.title("MNIST Digit Predictor")
uploaded = st.file_uploader("Upload digit image", type=["png", "jpg", "jpeg"])

if uploaded:
    image = Image.open(uploaded).convert("L")
    st.image(image, width=220)

    pixels = np.asarray(ImageOps.fit(image, (28, 28), Image.Resampling.LANCZOS))
    pixels = pixels.astype("float32") / 255.0
    if pixels.mean() > 0.5:
        pixels = 1.0 - pixels

    probabilities = load_model().predict(pixels.reshape(1, 784), verbose=0)[0]
    top = np.argsort(probabilities)[-3:][::-1]

    st.subheader("Top 3 predictions")
    for rank, index in enumerate(top, start=1):
        st.markdown(
            f'<div class="top-result">{rank}. Digit {index}: '
            f'{probabilities[index] * 100:.1f}%</div>',
            unsafe_allow_html=True,
        )
        st.progress(float(probabilities[index]))
