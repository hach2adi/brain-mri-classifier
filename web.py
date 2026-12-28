"""Flask dashboard. Run from the project root:  python web.py  then open http://127.0.0.1:5000"""
import base64
import csv
import io
import json
from datetime import datetime
from pathlib import Path

import torch
from flask import Flask, Response, abort, render_template, request, send_file
from PIL import Image, ImageOps

from src.data import get_transforms
from src.gradcam import GradCAM, overlay
from src.models import BUILDERS, build_model

OUT = Path("outputs")
NAMES = {"resnet50": "ResNet50", "efficientnet_b0": "EfficientNet-B0",
         "densenet121": "DenseNet121", "simple_cnn": "CNN simple"}
LABELS = {"glioma": "Gliome", "meningioma": "Méningiome",
          "notumor": "Aucune tumeur", "pituitary": "Hypophyse"}
LAYERS = {"resnet50": lambda m: m.layer4[-1], "efficientnet_b0": lambda m: m.features[-1],
          "densenet121": lambda m: m.features.denseblock4, "simple_cnn": lambda m: m[14]}
CLEAN = {"resnet50": 93.45, "efficientnet_b0": 93.45, "densenet121": 93.62, "simple_cnn": 79.13}  # evaluate_clean.py

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024
MODELS, DECISIONS, CASES = {}, {}, {}


def model(name):
    if name not in MODELS:
        ckpt = torch.load(OUT / f"{name}.pt", map_location="cpu")
        net = build_model(name, len(ckpt["classes"]), pretrained=False)
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        MODELS[name] = GradCAM(net, LAYERS[name](net)), ckpt["classes"]
    return MODELS[name]


def data_url(img):
    buf = io.BytesIO()
    ImageOps.pad(img, (420, 420), color="black").save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def analyse(source, filename, only=None):
    img = Image.open(source).convert("RGB")
    x = get_transforms()[1](img).unsqueeze(0)
    opinions, heat, shown = [], None, None
    for name in BUILDERS:
        if (only and name != only) or not (OUT / f"{name}.pt").exists():
            continue
        cam, classes = model(name)
        h, i, probs = cam(x)
        dist = [(LABELS[c], float(p) * 100) for c, p in zip(classes, probs)]
        opinions.append(dict(key=name, model=NAMES[name], cls=classes[i],
                             label=LABELS[classes[i]], score=float(probs[i]) * 100, dist=dist))
        if heat is None:
            heat, shown = h, NAMES[name]
    if not opinions:
        raise FileNotFoundError("Aucun fichier .pt dans outputs/")
    main = [o for o in opinions if o["key"] != "simple_cnn"] or opinions
    doubt = len({o["cls"] for o in main}) > 1 or min(o["score"] for o in main) < 80
    tumour = any(o["cls"] != "notumor" for o in main)
    rank, status = (0, "À vérifier") if doubt else (1, "Tumeur suspectée") if tumour else (2, "Aucune tumeur proposée")
    big = torch.nn.functional.interpolate(torch.from_numpy(heat)[None, None], size=img.size[::-1],
                                          mode="bilinear", align_corners=False)[0, 0].numpy()
    return dict(name=filename, rank=rank, status=status, opinions=opinions, cam_model=shown,
                image=data_url(img), heat=data_url(overlay(img, big)))


@app.route("/")
def dashboard():
    rows, curves = [], {}
    for n in BUILDERS:
        f = OUT / f"test_results_{n}.json"
        if f.exists():
            r = json.loads(f.read_text())
            rows.append(dict(name=NAMES[n], acc=r["test_accuracy"] * 100, clean=CLEAN[n],
                             f1=r["macro_f1"], glioma=r["glioma_recall"] * 100, params=r["params_m"]))
        h = OUT / f"history_{n}.json"
        if h.exists():
            # x: 12 epochs across 0..600, y: 50 % to 100 % across 200..0
            curves[NAMES[n]] = " ".join(f"{(e['epoch'] - 1) * 600 / 11:.0f},{200 - (e['val_acc'] * 100 - 50) * 4:.0f}"
                                        for e in json.loads(h.read_text()))
    best = max(rows, key=lambda r: r["acc"]) if rows else None
    return render_template("index.html", page="dash", rows=rows, curves=curves, best=best)


@app.route("/review", methods=["GET", "POST"])
def review():
    cases, error = [], None
    if request.method == "POST":
        try:
            cases = sorted((analyse(f.stream, f.filename) for f in request.files.getlist("images") if f.filename),
                           key=lambda c: c["rank"])
            for c in cases:  # every analysed image appears in the report
                DECISIONS.setdefault(c["name"], dict(
                    name=c["name"], choice="non relu", note="",
                    opinions="".join(f"{o['model']}: {o['label']} ({o['score']:.1f} %); " for o in c["opinions"]),
                    time=datetime.now().isoformat(timespec="seconds")))
            for c in cases:  # every analysed image goes into the report
                CASES[c["name"]] = "; ".join(f"{o['model']}: {o['label']} ({o['score']:.1f} %)"
                                             for o in c["opinions"])
        except (OSError, ValueError) as e:
            error = f"Analyse impossible : {e}"
    return render_template("index.html", page="review", cases=cases, error=error, labels=LABELS)


@app.post("/decide")
def decide():
    d = request.get_json()
    DECISIONS[d["name"]] = dict(d, time=datetime.now().isoformat(timespec="seconds"))
    return {"ok": True}


@app.get("/report.csv")
def report():
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=";")  # opens in columns in French Excel
    w.writerow(["fichier", "avis des modèles", "décision du médecin", "commentaire", "date", "avertissement"])
    safe = lambda t: "'" + t if t[:1] and t[0] in "=+-@" else t  # no spreadsheet formulas
    for name, opinions in CASES.items():
        d = DECISIONS.get(name, {})
        w.writerow([safe(name), opinions, d.get("choice", "non relu"), safe(d.get("note", "")),
                    d.get("time", ""), "Prototype de recherche"])
    return Response(buf.getvalue().encode("utf-8-sig"), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=rapport.csv"})


TEST = Path("data/Testing")


@app.route("/analyse", methods=["GET", "POST"])
def single():
    available = {n: NAMES[n] for n in BUILDERS if (OUT / f"{n}.pt").exists()}
    case, truth, error = None, None, None
    form = request.form
    if request.method == "POST":
        try:
            name = form.get("model")
            if name not in available:
                raise ValueError("modèle indisponible")
            f = request.files.get("image")
            if f and f.filename:
                case = analyse(f.stream, f.filename, name)
            elif form.get("truth") in LABELS:
                files = sorted((TEST / form["truth"]).iterdir())
                p = files[min(max(int(form.get("number") or 1), 1), len(files)) - 1]
                truth, case = LABELS[form["truth"]], analyse(p, p.name, name)
            else:
                raise ValueError("importez une image ou choisissez une classe du test")
        except (OSError, ValueError, IndexError) as e:
            error = f"Analyse impossible : {e}"
    return render_template("index.html", page="single", models=available, case=case, truth=truth,
                           error=error, form=form, labels=LABELS, has_test=TEST.exists())


@app.route("/compare")
def compare():
    figs = [(NAMES[n], n) for n in BUILDERS if (OUT / f"confusion_matrix_{n}.png").exists()]
    return render_template("index.html", page="compare", figs=figs)


@app.route("/limits")
def limits():
    return render_template("index.html", page="limits", pairs=(OUT / "duplicate_pairs.png").exists())


@app.route("/figure/<name>")
def figure(name):
    allowed = {f"confusion_matrix_{n}" for n in BUILDERS} | {"duplicate_pairs"}
    if name not in allowed or not (OUT / f"{name}.png").exists():
        abort(404)
    return send_file((OUT / f"{name}.png").resolve())


if __name__ == "__main__":
    app.run(debug=False)
