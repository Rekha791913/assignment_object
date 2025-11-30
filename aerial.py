import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load the saved model
model = tf.keras.models.load_model("/Users/rekha/Desktop/best_model_for_streamlit.keras")

# Class names
class_names = ["bird", "drone"]

# Streamlit UI Layout
st.set_page_config(page_title="Bird vs Drone Classification", page_icon="🛫")
st.title("🛫 Bird vs Drone Classifier")
st.write("Upload an image to classify whether it's a **Bird** or a **Drone**.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess image
    image = image.resize((224, 224))
    image_array = np.array(image) / 255.0
    image_batch = np.expand_dims(image_array, axis=0)

    # Predict
    predictions = model.predict(image_batch)
    result_index = np.argmax(predictions)
    confidence = np.max(predictions)

    # Display Result
    st.subheader("Prediction Result")
    st.write(f"**Class:** {class_names[result_index].upper()}")
    st.write(f"**Confidence:** {confidence * 100:.2f}%")