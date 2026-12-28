"""Demo app. Run from the project root:  streamlit run app.py"""
import hashlib
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps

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
.stApp {background:#EEF4F7;}
header[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:1250px; padding-top:2rem;}
[data-testid="stSidebar"] {background:#1D2140;}
[data-testid="stSidebar"] * {color:#E9ECF8;}
[data-testid="stSidebar"] [role="radiogroup"] label {width:100%; padding:11px 14px; border-radius:10px; margin:2px 0;}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {display:none;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#2C3261;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:#FF7A66;}
.logo {font-size:1.35rem; font-weight:800; padding:4px 6px 18px;}
.title {font-size:1.9rem; font-weight:800; color:#1D2140; margin-bottom:14px;}
h3 {color:#1D2140;}
[class*="st-key-card"] {background:#fff; border-radius:14px; padding:18px 20px;
  box-shadow:0 6px 18px rgba(29,33,64,.07);}
.kpi {background:#fff; border-radius:14px; overflow:hidden; box-shadow:0 6px 18px rgba(29,33,64,.07); margin-bottom:10px;}
.kpi h4 {background:#1D2140; color:#fff; margin:0; padding:10px 16px; font-size:.95rem;}
.kpi b {display:block; font-size:2.1rem; color:#1D2140; padding:10px 16px 0;}
.kpi p {margin:0; padding:0 16px 14px; color:#6B7190; font-size:.85rem; border-bottom:6px solid var(--c);}
.op {display:flex; justify-content:space-between; gap:10px; padding:10px 12px; margin-bottom:8px;
     background:#fff; border-left:6px solid var(--c); border-radius:10px;}
.op small {color:#6B7190;}
.verdict {border-left:8px solid var(--c); background:#fff; padding:14px 18px; border-radius:12px;}
.verdict b {font-size:1.6rem; color:#1D2140; display:block;}
.bar {display:grid; grid-template-columns:170px 1fr 56px; gap:10px; align-items:center; margin:6px 0; font-size:.9rem;}
.track {background:#DCE5EC; height:10px; border-radius:5px;} .fill {background:#2BB3A3; height:10px; border-radius:5px;}
[data-testid="stImage"] img {border-radius:10px;}
</style>""", unsafe_allow_html=True)


def colour(label):
    return "#2BB3A3" if label == "notumor" else "#FF7A66"


def show_pair(img, heat, opacity=0.45, size=360):
    """Image and Grad-CAM side by side, keeping the original proportions."""
    w, h = img.size
    full = torch.nn.functional.interpolate(torch.from_numpy(heat)[None, None], size=(h, w),
                                           mode="bilinear", align_corners=False)[0, 0].numpy()
    a, b = st.columns(2)
    for col, pic, text in ((a, img, "Image d’origine"),
                           (b, overlay(img, full, alpha=opacity), "Grad-CAM : rouge = zone qui a compté")):
        col.image(ImageOps.pad(pic, (size, size), color="black"), caption=text, width="stretch")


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

        show_pair(img, heat, opacity)

        pred, conf = classes[idx], float(probs[idx])
        color = "#0F8A80" if pred == "notumor" else "#FF7A66"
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


def review_tab():
    pretrained = [n for n in ("resnet50", "efficientnet_b0", "densenet121", "simple_cnn") if (OUT / f"{n}.pt").exists()]
    if not pretrained:
        st.info("Placez les fichiers .pt dans le dossier outputs.")
        return
    if len(pretrained) < 2:
        st.info("Un seul modèle disponible : pas de second avis possible.")
    files = st.file_uploader("Coupes IRM à relire (sans donnée identifiant un patient)", type=["jpg", "jpeg", "png"],
                             accept_multiple_files=True, key="batch")
    if not files:
        return

    decisions = st.session_state.setdefault("decisions", {})
    cases = []
    for f in files:
        key = hashlib.sha1(f.getvalue()).hexdigest()
        img = Image.open(f).convert("RGB")
        x = get_transforms()[1](img).unsqueeze(0)
        opinions = {}
        for n in pretrained:
            _, idx, probs = load(n)[0](x)
            opinions[n] = (load(n)[1][idx], float(probs[idx]))
        # the simple CNN is shown for reference but does not drive the priority
        main_ops = {n: o for n, o in opinions.items() if n != "simple_cnn"} or opinions
        classes = [c for c, _ in main_ops.values()]
        agree = len(set(classes)) == 1
        doubt = not agree or min(p for _, p in main_ops.values()) < 0.80
        tumour = any(c != "notumor" for c in classes)
        rank, status = ((0, "À vérifier en premier") if doubt else
                        (1, "Tumeur suspectée") if tumour else (2, "Aucune tumeur proposée"))
        cases.append(dict(key=key, name=f.name, img=img, x=x, opinions=opinions,
                          rank=rank, status=status, agree=agree))
    cases.sort(key=lambda c: c["rank"])

    done = sum(c["key"] in decisions for c in cases)
    st.progress(done / len(cases), text=f"{done} cas relus sur {len(cases)}")
    i = st.selectbox("File de relecture", range(len(cases)),
                     format_func=lambda i: f"{cases[i]['status']} : {cases[i]['name']}")
    c = cases[i]

    main = pretrained[0]
    heat, _, _ = load(main)[0](c["x"])
    left, right = st.columns([2, 1], gap="large")
    with left:
        show_pair(c["img"], heat)
        st.caption(f"Carte produite par {NAMES[main]}.")
    with right:
        st.markdown("**Avis des modèles**")
        st.markdown("".join(
            f'<div class="op" style="--c:{colour(cl)}"><span>{NAMES[n]}<br><small>'
            f'{"référence, moins fiable" if n == "simple_cnn" else "pré-entraîné"}</small></span>'
            f'<span style="text-align:right"><b>{LABELS[cl]}</b><br><small>{p:.1%}</small></span></div>'
            for n, (cl, p) in c["opinions"].items()), unsafe_allow_html=True)
        if not c["agree"]:
            st.error("Les modèles pré-entraînés ne sont pas d’accord.")
        else:
            st.caption("Un accord ne garantit pas que la réponse est juste.")

    old = decisions.get(c["key"], {})
    with st.form(f"form_{c['key']}"):
        options = list(LABELS) + ["uncertain"]
        choice = st.radio("Décision du médecin", options, horizontal=True,
                          index=options.index(old["choice"]) if old else None,
                          format_func=lambda k: LABELS.get(k, "Incertain"))
        note = st.text_area("Commentaire", old.get("note", ""))
        if st.form_submit_button("Enregistrer la décision"):
            if choice is None:
                st.error("Choisissez une décision avant d’enregistrer.")
            else:
                decisions[c["key"]] = {"choice": choice, "note": note}
                st.rerun()

    rows = []
    for c in cases:
        d = decisions.get(c["key"], {})
        row = {"fichier": c["name"], "priorité": c["status"]}
        row.update({NAMES[n]: f"{LABELS[cl]} ({p:.1%})" for n, (cl, p) in c["opinions"].items()})
        row["décision du médecin"] = LABELS.get(d.get("choice"), "Incertain") if d else "non relu"
        row["commentaire"] = d.get("note", "")
        row["avertissement"] = "Prototype de recherche, non validé cliniquement"
        rows.append(row)
    st.download_button("Télécharger le rapport (CSV)", pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig"),
                       "rapport_relecture.csv", "text/csv")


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
                 color=["#1D2140", "#FF7A66"], horizontal=True, height=300)
    n = st.selectbox("Matrice de confusion", list(BUILDERS), format_func=NAMES.get)
    cm = OUT / f"confusion_matrix_{n}.png"
    if cm.exists():
        st.image(str(cm), width=480)


def limits_tab():
    st.subheader("Ce que l’application ne fait pas")
    st.markdown("""
- Elle n’est pas validée cliniquement et ne remplace pas un médecin.
- Elle choisit toujours parmi 4 classes, même si l’image n’est pas une IRM.
- Elle analyse une seule coupe, sans le reste de l’examen.
- Grad-CAM montre ce qui a influencé la réponse, pas la position exacte d’une tumeur.
""")


def card(column, title, value, note, color):
    column.markdown(f'<div class="kpi"><h4>{title}</h4><b>{value}</b>'
                    f'<p style="--c:{color}">{note}</p></div>', unsafe_allow_html=True)


def home_page():
    res = {n: json.loads(f.read_text()) for n in BUILDERS
           if (f := OUT / f"test_results_{n}.json").exists()}
    if not res:
        st.info("Lancez d’abord l’évaluation des modèles.")
        return
    best = max(res, key=lambda n: res[n]["test_accuracy"])
    c = st.columns(4)
    card(c[0], "Meilleure exactitude", f'{res[best]["test_accuracy"]:.1%}', NAMES[best], "#2BB3A3")
    card(c[1], "Rappel gliome", f'{res[best]["glioma_recall"]:.1%}', "le point faible", "#FF7A66")
    card(c[2], "Quasi-doublons", "28 %", "455 images de test sur 1 600", "#FFC15E")
    card(c[3], "Images de test", "1 600", f"{len(res)} modèles comparés", "#6C72CB")

    left, right = st.columns([3, 2])
    with left, st.container(key="card_acc"):
        st.subheader("Effet des quasi-doublons sur l’exactitude")
        # values printed by evaluate_clean.py
        clean = {"resnet50": .9345, "efficientnet_b0": .9345, "densenet121": .9362, "simple_cnn": .7913}
        df = pd.DataFrame({"Test complet": [100 * r["test_accuracy"] for r in res.values()],
                           "Sans doublons": [100 * clean[n] for n in res]},
                          index=[NAMES[n] for n in res])
        st.bar_chart(df, stack=False, color=["#1D2140", "#2BB3A3"], height=300, y_label="%")
    with right, st.container(key="card_curve"):
        st.subheader("Apprentissage")
        curves = {NAMES[n]: pd.Series({e["epoch"]: 100 * e["val_acc"] for e in json.loads(f.read_text())})
                  for n in BUILDERS if (f := OUT / f"history_{n}.json").exists()}
        if curves:
            colors = ["#1D2140", "#2BB3A3", "#FF7A66", "#FFC15E"][:len(curves)]
            st.line_chart(pd.DataFrame(curves), color=colors, height=300,
                          x_label="époque", y_label="validation (%)")


PAGES = {"🏠  Tableau de bord": home_page, "🩺  Revue médicale": review_tab,
         "🔍  Analyser une image": analyse_tab, "📊  Comparer les modèles": results_tab,
         "⚠️  Limites": limits_tab}
with st.sidebar:
    st.markdown('<div class="logo">🧠 NeuroScan</div>', unsafe_allow_html=True)
    choice = st.radio("Menu", list(PAGES), label_visibility="collapsed")
    st.caption("Prototype de recherche, non validé cliniquement.")
st.markdown(f'<div class="title">{choice.split("  ", 1)[1]}</div>', unsafe_allow_html=True)
PAGES[choice]()
