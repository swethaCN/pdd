import streamlit as st
import numpy as np
import tensorflow as tf
import cv2
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input

# -----------------------------
# Load model
# -----------------------------
model = tf.keras.models.load_model("model/model.keras")

# -----------------------------
# Class labels
# -----------------------------
class_names = [
'Pepper__bell___Bacterial_spot',
'Pepper__bell___healthy',
'Potato___Early_blight',
'Potato___Late_blight',
'Potato___healthy',
'Tomato_Bacterial_spot',
'Tomato_Early_blight',
'Tomato_Late_blight',
'Tomato_Leaf_Mold',
'Tomato_Septoria_leaf_spot',
'Tomato_Spider_mites_Two_spotted_spider_mite',
'Tomato__Target_Spot',
'Tomato__Tomato_YellowLeaf__Curl_Virus',
'Tomato__Tomato_mosaic_virus',
'Tomato_healthy'
]

# -----------------------------
# Recommendations
# -----------------------------
recommendations = {
    "Tomato_Early_blight": "Apply fungicide and remove infected leaves.",
    "Tomato_Late_blight": "Use copper-based fungicide immediately.",
    "Tomato_Leaf_Mold": "Improve ventilation and apply fungicide.",
    "Tomato__Target_Spot": "Use resistant varieties and fungicides.",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "Control whiteflies using insecticides.",
    "Potato___Late_blight": "Apply fungicide and avoid water stagnation.",
    "Potato___Early_blight": "Use crop rotation and fungicides.",
    "default": "Consult an agricultural expert for treatment."
}

# -----------------------------
# UI
# -----------------------------
st.title("🌿 Plant Disease Detection System")
st.write("Upload a leaf image to detect disease and get recommendations.")

uploaded_file = st.file_uploader("Upload Leaf Image", type=["jpg", "png", "jpeg"])

# -----------------------------
# IMPORTANT FIX: Only run if image is uploaded
# -----------------------------
if uploaded_file is not None:

    # Convert uploaded file to bytes ONCE
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)

    # Display image
    st.image(uploaded_file, caption="Uploaded Image", width=300)

    # -----------------------------
    # Preprocess for model
    # -----------------------------
    img = cv2.imdecode(file_bytes, 1)
    img_resized = cv2.resize(img, (224, 224))

    img_array = np.expand_dims(img_resized, axis=0)
    img_array = preprocess_input(img_array)

    # -----------------------------
    # Prediction
    # -----------------------------
    preds = model.predict(img_array)
    pred_index = np.argmax(preds)
    confidence = np.max(preds)

    predicted_class = class_names[pred_index]

    st.subheader(f"🌱 Prediction: {predicted_class}")
    st.write(f"Confidence: {confidence:.2f}")

    # -----------------------------
    # Recommendation
    # -----------------------------
    rec = recommendations.get(predicted_class, recommendations["default"])
    st.info(f"💡 Recommendation: {rec}")

    # -----------------------------
    # Grad-CAM
    # -----------------------------
    st.subheader("🔥 Model Attention (Grad-CAM)")

    last_conv_layer = model.get_layer("top_conv")

    grad_model = tf.keras.models.Model(
        [model.inputs],
        [last_conv_layer.output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)

        # FIX for list issue
        if isinstance(predictions, list):
            predictions = predictions[0]

        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = np.maximum(heatmap, 0) / np.max(heatmap)

    # -----------------------------
    # Overlay heatmap
    # -----------------------------
    heatmap = cv2.resize(heatmap, (224,224))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    superimposed_img = cv2.addWeighted(img_resized, 0.6, heatmap, 0.4, 0)

    st.image(cv2.cvtColor(superimposed_img, cv2.COLOR_BGR2RGB))

else:
    st.info("👆 Please upload an image to start prediction.")