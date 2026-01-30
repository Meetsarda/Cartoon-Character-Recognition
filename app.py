import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = "cartoon_model.h5"
IMG_SIZE = (224, 224)

CLASS_NAMES = [
    "doraemon",
    "jerry",
    "mickey",
    "naruto",
    "pikachu",
    "shinchan",
    "spongebob",
    "tom"
]


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()


st.set_page_config(
    page_title="Cartoon Character Recognition",
    layout="centered"
)

st.title("🎨 Cartoon Character Recognition")
st.caption("A deep learning system to identify cartoon character faces")

st.divider()


uploaded_file = st.file_uploader(
    "Upload a cartoon face image",
    type=["jpg", "jpeg", "png"]
)


def preprocess_image(image):
    image = image.resize(IMG_SIZE)
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image


if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns([1, 1])

   
    with col1:
        st.image(image, caption="Uploaded Image", width=300)

    
    with col2:
        img_array = preprocess_image(image)
        preds = model.predict(img_array)[0]

        pred_idx = np.argmax(preds)
        pred_class = CLASS_NAMES[pred_idx]
        confidence = preds[pred_idx] * 100  

        if confidence >= 60:
            reliability = "High"
        elif confidence >= 40:
            reliability = "Medium"
        else:
            reliability = "Low"

        st.subheader("🎯 Prediction")

        st.markdown(
            f"<h2 style='margin-bottom:0'>{pred_class.capitalize()}</h2>",
            unsafe_allow_html=True
        )
        st.caption("Predicted Character")

        st.write(f"**Reliability:** {reliability}")

        if reliability == "Low":
            st.write(
                "The model is less confident. "
                "This character may resemble others in the dataset."
            )
