"""Phase 7: Streamlit demo. Run from the project root:  streamlit run app.py"""
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from src.data import get_transforms
from src.gradcam import GradCAM, overlay
from src.models import build_resnet50

LABELS = {"glioma": "Glioma", "meningioma": "Meningioma",
          "notumor": "No tumor", "pituitary": "Pituitary tumor"}
THRESHOLD = 0.80  # below this confidence we show a warning

st.set_page_config(page_title="Brain MRI Classifier", page_icon="🧠", layout="wide")
st.title("🧠 Brain MRI Tumor Classifier")
st.warning("Educational demo only. Not a medical device and not for diagnosis.")


@st.cache_resource
def load_model():
    ckpt = torch.load("outputs/resnet50.pt", map_location="cpu")
    classes = ckpt["classes"]
    model = build_resnet50(len(classes), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    # GradCAM is created once here: creating it per upload would stack up hooks on the model
    return model, GradCAM(model, model.layer4[-1]), classes


model, cam, classes = load_model()

file = st.file_uploader("Upload a brain MRI slice (jpg or png)", type=["jpg", "jpeg", "png"])

if file:
    img = Image.open(file).convert("RGB")
    _, eval_tf = get_transforms()
    heat, idx, probs = cam(eval_tf(img).unsqueeze(0))
    name = LABELS.get(classes[idx], classes[idx])

    col1, col2, col3 = st.columns(3)
    col1.image(img, caption="Input MRI")
    col2.image(overlay(img, heat), caption=f"Grad-CAM for '{name}'")
    with col3:
        st.subheader(name)
        st.metric("Confidence", f"{probs[idx] * 100:.1f}%")
        if probs[idx] < THRESHOLD:
            st.warning("Low confidence: this case would need human review.")
        st.bar_chart(pd.DataFrame({"probability": probs}, index=[LABELS.get(c, c) for c in classes]))
    st.caption("Red areas of the heatmap are the regions that most influenced the prediction.")