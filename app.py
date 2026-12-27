"""Demo app. Run from the project root:  streamlit run app.py"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image

from src.data import get_transforms
from src.gradcam import GradCAM, overlay
from src.models import BUILDERS, build_model

OUT = Path("outputs")
TEST = Path("data/Testing")
NAMES = {"resnet50": "ResNet50", "efficientnet_b0": "EfficientNet-B0",
         "densenet121": "DenseNet121", "simple_cnn": "CNN simple"}
LABELS = {"glioma": "Gliome", "meningioma": "Méningiome",
          "notumor": "Aucune tumeur", "pituitary": "Tumeur de l’hypophyse"}
# last convolutional block of each network, for Grad-CAM
LAYERS = {"resnet50": lambda m: m.layer4[-1],
          "efficientnet_b0": lambda m: m.features[-1],
          "densenet121": lambda m: m.features.denseblock4,
          "simple_cnn": lambda m: m[14]}

st.set_page_config(page_title="IRM cérébrales", page_icon="🧠", layout="wide")
st.markdown("""<style>
h1, h2, h3 {font-family: Georgia, 'Cambria', serif; color:#14325C;}
.head {background:#0B2545; padding:28px 32px; border-radius:6px; margin-bottom:18px;}
.head h1 {color:#fff; margin:0; padding:0; font-size:2.1rem;}
.head p {color:#B9CBE0; margin:8px 0 0;}
.verdict {border-left:8px solid var(--c); background:#EAF1F4; padding:16px 22px;}
.verdict b {font-family:Georgia,serif; font-size:2rem; color:#14325C; display:block;}
.bar {display:grid; grid-template-columns:190px 1fr 64px; gap:12px; align-items:center; margin:8px 0;}
.track {background:#EAF1F4; height:12px;} .fill {background:#0F8A80; height:12px;}
</style>
<div class="head"><h1>Lecture assistée d’IRM cérébrales</h1>
<p>Le modèle propose une classe et montre la zone qui a influencé sa réponse.</p></div>""",
            unsafe_allow_html=True)


@st.cache_resource
def load(name):
    ckpt = torch.load(OUT / f"{name}.pt", map_location="cpu")
    model = build_model(name, len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return GradCAM(model, LAYERS[name](model)), ckpt["classes"]


def analyse_tab():
    available = [n for n in BUILDERS if (OUT / f"{n}.pt").exists()]
    if not available:
        st.info("Aucun modèle trouvé. Placez les fichiers .pt dans le dossier outputs.")
        return

    left, right = st.columns([1, 2], gap="large")
    with left:
        name = st.selectbox("Modèle", available, format_func=NAMES.get)
        sources = ["Importer une image"] + (["Image du jeu de test"] if TEST.exists() else [])
        source = st.radio("Source", sources)
        path, truth = None, None
        if source == "Importer une image":
            path = st.file_uploader("Coupe IRM (jpg ou png)", type=["jpg", "jpeg", "png"])
        else:
            truth = st.selectbox("Classe réelle", list(LABELS), format_func=LABELS.get)
            files = sorted((TEST / truth).iterdir())
            i = st.number_input(f"Image n° (1 à {len(files)})", 1, len(files), 1)
            path = files[i - 1]
        opacity = st.slider("Intensité de la carte de chaleur", 0.0, 0.8, 0.45, 0.05)

    with right:
        if path is None:
            st.info("Importez une coupe IRM pour lancer l’analyse.")
            return
        img = Image.open(path).convert("RGB")
        cam, classes = load(name)
        heat, idx, probs = cam(get_transforms()[1](img).unsqueeze(0))

        a, b = st.columns(2)
        a.image(img.resize((448, 448)), caption="Image d’origine", width="stretch")
        b.image(overlay(img.resize((448, 448)), cv_resize(heat), alpha=opacity),
                caption="Grad-CAM : le rouge a le plus compté", width="stretch")

        pred, conf = classes[idx], float(probs[idx])
        color = "#0F8A80" if pred == "notumor" else "#C8553D"
        st.markdown(f'<div class="verdict" style="--c:{color}">Proposition du modèle'
                    f'<b>{LABELS[pred]}</b>score de confiance : {conf:.1%}</div>',
                    unsafe_allow_html=True)
        if truth:
            if truth == pred:
                st.success("Correct : la proposition correspond à la classe réelle.")
            else:
                st.error(f"Erreur : la classe réelle est « {LABELS[truth]} ».")
        if pred == "notumor":
            st.warning("« Aucune tumeur » n’exclut rien : le modèle manque des gliomes.")
        if conf < 0.80:
            st.warning("Confiance faible : ce cas demande une relecture humaine.")
        st.markdown("".join(
            f'<div class="bar"><span>{LABELS[c]}</span><div class="track">'
            f'<div class="fill" style="width:{p:.1%}"></div></div><span>{p:.1%}</span></div>'
            for c, p in zip(classes, probs.tolist())), unsafe_allow_html=True)
        st.caption("Le score n’est pas calibré : le modèle peut se tromper avec 99 % de confiance.")


def cv_resize(heat):
    """Resize the 224x224 heatmap to the displayed 448x448 size."""
    return torch.nn.functional.interpolate(
        torch.from_numpy(heat)[None, None], size=(448, 448), mode="bilinear",
        align_corners=False)[0, 0].numpy()


def results_tab():
    rows = []
    for n in BUILDERS:
        f = OUT / f"test_results_{n}.json"
        if f.exists():
            r = json.loads(f.read_text())
            rows.append({"Modèle": NAMES[n], "Exactitude": r["test_accuracy"],
                         "F1 macro": r["macro_f1"], "Rappel gliome": r["glioma_recall"],
                         "Paramètres (M)": r["params_m"]})
    if not rows:
        st.info("Aucun résultat. Lancez l’évaluation des modèles.")
        return
    df = pd.DataFrame(rows).set_index("Modèle")
    st.subheader("Résultats sur le jeu de test")
    st.dataframe(df.style.format({"Exactitude": "{:.2%}", "F1 macro": "{:.4f}",
                                  "Rappel gliome": "{:.2%}", "Paramètres (M)": "{:.1f}"}),
                 width="stretch")
    st.bar_chart(df[["Exactitude", "Rappel gliome"]], stack=False,
                 color=["#14325C", "#C8553D"])
    n = st.selectbox("Matrice de confusion", list(BUILDERS), format_func=NAMES.get)
    cm = OUT / f"confusion_matrix_{n}.png"
    if cm.exists():
        st.image(str(cm), width=560)


def limits_tab():
    st.subheader("Ce que l’application ne fait pas")
    st.markdown("""
- Elle n’est pas validée cliniquement et ne remplace pas un médecin.
- Elle choisit toujours parmi 4 classes, même si l’image n’est pas une IRM.
- Elle analyse une seule coupe, sans le reste de l’examen.
- Grad-CAM montre ce qui a influencé la réponse, pas la position exacte d’une tumeur.
""")


for tab, page in zip(st.tabs(["Analyser une image", "Comparer les modèles", "Limites"]),
                     [analyse_tab, results_tab, limits_tab]):
    with tab:
        page()
