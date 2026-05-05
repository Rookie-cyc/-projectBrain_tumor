import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image as keras_image
from tensorflow.keras.layers import Layer
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve, auc
)
from sklearn.preprocessing import LabelBinarizer
from keras.utils import custom_object_scope
from tensorflow.keras.applications import InceptionV3

import io
import base64
from math import pi
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D,Flatten, GlobalAveragePooling2D, Dense
image_size_map = {
    "CNN": (128, 128),
    "VGG16": (224, 224),
    "ResNet50": (224, 224),
    "MobileNetV2": (224, 224),
}

class_names = ['glioma', 'meningioma', 'no_tumor', 'pituitary']

st.set_page_config(page_title="Brain Tumor Diagnosis", layout="wide")
st.sidebar.title("🧠 Navigation")

# Define the page before using it
page = st.sidebar.radio("Go to", ["Upload & Diagnose", "Model Comparison", "Model Info"])

# CNN model
model = Sequential()

model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

# ✅ Use Flatten instead of GAP
model.add(Flatten())

model.add(Dense(128, activation='relu'))
model.add(Dense(4, activation='softmax'))

@st.cache_resource
def load_data(model_name):
    target_size = image_size_map.get(model_name, (224, 224))
    datagen = ImageDataGenerator(validation_split=0.2, rescale=1./255)

    train_data = datagen.flow_from_directory(
        "data/training",
        target_size=target_size,
        batch_size=32,
        class_mode="categorical",
        subset='training',
        shuffle=True
    )
    val_data = datagen.flow_from_directory(
        "data/training",
        target_size=target_size,
        batch_size=32,
        class_mode="categorical",
        subset='validation',
        shuffle=False
    )
    return train_data, val_data


class DummyLayer(Layer):
    def __init__(self, **kwargs):
        super(DummyLayer, self).__init__()

    def call(self, inputs):
        return inputs

@st.cache_resource
def load_all_models():
    custom_objects = {
        'Cast': DummyLayer,
        'lambda': DummyLayer,
        '<lambda>': DummyLayer,
    }

    with custom_object_scope(custom_objects):
        return {
            "CNN": load_model("models/cnn_model.h5", compile=False),
            "VGG16": load_model("models/vgg16_model.h5", compile=False),
            "ResNet50": load_model("models/resnet50_model.h5", compile=False),
            "MobileNetV2": load_model("models/mobilenet_model.h5", compile=False),
        }

models = load_all_models()

from tensorflow.keras.applications.inception_v3 import preprocess_input as preprocess_inception

def preprocess_image(img, model_name):
    target_size = image_size_map.get(model_name, (224, 224))
    img_resized = img.resize(target_size)  # Resizing image to the expected input size
    if img_resized.mode != 'RGB':
        img_resized = img_resized.convert('RGB')  # Convert image to RGB if not already in RGB
    img_array = keras_image.img_to_array(img_resized) / 255.0  # Normalize image

    # Handle InceptionV3 preprocessing separately
    if model_name == "InceptionV3":
        img_array = preprocess_inception(img_array)  # Use InceptionV3-specific preprocessing

    return np.expand_dims(img_array, axis=0)  # Add batch dimension

def evaluate_model(model, val_data):
    y_true = val_data.classes
    y_pred_probs = model.predict(val_data)
    y_pred = np.argmax(y_pred_probs, axis=1)

    lb = LabelBinarizer()
    y_true_bin = lb.fit_transform(y_true)

    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, output_dict=True)

    return (
        accuracy_score(y_true, y_pred),
        precision_score(y_true, y_pred, average='macro'),
        recall_score(y_true, y_pred, average='macro'),
        f1_score(y_true, y_pred, average='macro'),
        roc_auc_score(y_true_bin, y_pred_probs, multi_class='ovr'),
        cm, y_true_bin, y_pred_probs, report
    )

def plot_confusion_matrix(cm, name):
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title(f"{name} - Confusion Matrix")
    st.pyplot(fig)


from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

def plot_roc_curve(y_true_bin, y_pred_probs, name):
    n_classes = y_pred_probs.shape[1]
    fpr = {}
    tpr = {}
    roc_auc = {}

    fig, ax = plt.subplots()
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_pred_probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
        ax.plot(fpr[i], tpr[i], label=f'Class {i} (AUC = {roc_auc[i]:.2f})')

    ax.plot([0, 1], [0, 1], 'k--')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f'{name} - ROC Curve')
    ax.legend(loc="lower right")
    st.pyplot(fig)

def plot_radar_chart(metrics_df):
    categories = list(metrics_df.columns[1:])
    N = len(categories)
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))

    for i in range(len(metrics_df)):
        values = metrics_df.loc[i].drop("Model").values.flatten().tolist()
        values += values[:1]
        angles = [n / float(N) * 2 * pi for n in range(N)]
        angles += angles[:1]
        ax.plot(angles, values, label=metrics_df.loc[i, "Model"])
        ax.fill(angles, values, alpha=0.1)

    ax.set_xticks([n / float(N) * 2 * pi for n in range(N)])
    ax.set_xticklabels(categories)
    ax.set_title("Model Metric Radar Chart")
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    st.pyplot(fig)

# --- Upload & Diagnose ---
if page == "Upload & Diagnose":
    st.title("🩺 Brain Tumor Classifier")
    uploaded = st.file_uploader("Upload MRI Image", type=["jpg", "jpeg", "png"])

    if uploaded is not None:
        img = Image.open(uploaded)
        st.image(img, caption="Uploaded Image", width=300)
        st.write("### Predictions")

        for model_name, model in models.items():
            img_array = preprocess_image(img, model_name)
            
            # Move this line inside the loop
            st.write(f"Model: {model_name} | Image shape: {img_array.shape}")  # This ensures the image shape is visible

            try:
                # Predict the class of the uploaded image
                pred = model.predict(img_array)
                pred_class = np.argmax(pred)
                pred_label = class_names[pred_class]
                confidence = np.max(pred) * 100

                # Display the model name, prediction, and confidence
                st.subheader(f"🔬 Model: {model_name}")
                st.write(f"**Prediction**: {pred_label} ({confidence:.2f}%)")

            except Exception as e:
                st.error(f"❌ Error with model {model_name}: {str(e)}")  # Show error if something goes wrong

# --- Model Comparison ---
elif page == "Model Comparison":
    st.title("📊 Model Comparison Dashboard")
    
   
    if st.button("Evaluate Models"):
        results = {}
        metric_table = []

        for name, model in models.items():
            st.write(f"🔍 Evaluating **{name}**...")
            
            # Load data again only if needed by model (optional)
            _, val_data = load_data(name)

            accuracy, precision, recall, f1, auc_score, cm, y_true_bin, y_pred_probs, report = evaluate_model(model, val_data)
            
            # Store results
            results[name] = {
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "auc": auc_score,
                "cm": cm,
                "y_true_bin": y_true_bin,
                "y_pred_probs": y_pred_probs,
                "report": report
            }

            # Add to table
            metric_table.append([name, accuracy, precision, recall, f1, auc_score])

            # Plot confusion matrix
            plot_confusion_matrix(cm, name)

            # Plot ROC curve
            plot_roc_curve(y_true_bin, y_pred_probs, name)

            # Show classification report
            st.write("### 📋 Evaluation Report")
            st.json(report)

        # Display metrics table
        st.write("### 📈 Comparison Table")
        df_metrics = pd.DataFrame(metric_table, columns=["Model", "Accuracy", "Precision", "Recall", "F1-Score", "AUC"])
        st.dataframe(df_metrics.style.highlight_max(axis=0, color='lightgreen'))


        df_metrics = pd.DataFrame(metric_table, columns=["Model", "Accuracy", "Precision", "Recall", "F1 Score", "AUC"])
        st.dataframe(df_metrics.set_index("Model"))

        # Radar Chart
        plot_radar_chart(df_metrics)

        # CSV Download
        csv = df_metrics.to_csv(index=False).encode('utf-8')
        st.download_button("📥 Download Metrics as CSV", csv, "model_metrics.csv", "text/csv")

# --- Model Info ---
elif page == "Model Info":
    st.title("📚 Model Info")
    st.markdown("""
    | Model        | Description |
    |--------------|-------------|
    | **CNN**      | Custom convolutional network |
    | **VGG16**    | Transfer learning with VGG16 |
    | **ResNet50** | Transfer learning with ResNet50 |
    | **MobileNetV2** | Lightweight mobile-friendly model |
    """)