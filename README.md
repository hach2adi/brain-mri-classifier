# Brain MRI Tumor Classification with Explainable AI 

Deep learning pipeline that classifies brain MRI slices into 4 classes (**glioma, meningioma, pituitary tumor, no tumor**), compares several CNN architectures, and explains each prediction with **Grad-CAM** heatmaps. Includes a Streamlit demo app.

> Educational project. Not a medical device and not validated for clinical use.

<!-- Add a screenshot of the app here once saved in docs/app_screenshot.png:
![App demo](docs/app_screenshot.png)
-->

## Results (test set, 1,600 unseen images)

| Model | Test accuracy | Macro F1 | Glioma recall | Params (M) | Train time (T4 GPU) |
|---|---|---|---|---|---|
| ResNet50 (fine-tuned) | 95.00% | 0.9488 | 81.75% | 23.5 | 10.4 min |
| EfficientNet-B0 | TBD | TBD | TBD | TBD | TBD |
| DenseNet121 | TBD | TBD | TBD | TBD | TBD |
| Simple CNN (from scratch) | TBD | TBD | TBD | TBD | TBD |

ResNet50, per class:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| glioma | 0.9970 | 0.8175 | 0.8984 |
| meningioma | 0.8921 | 0.9925 | 0.9396 |
| notumor | 0.9385 | 0.9925 | 0.9648 |
| pituitary | 0.9876 | 0.9975 | 0.9925 |

![Confusion matrix](outputs/confusion_matrix.png)
![Training curves](outputs/training_curves.png)

## Key findings

- **Transfer learning works fast.** Fine-tuned ResNet50 reached 91.5% validation accuracy after a single epoch, and its best validation accuracy was 99.29%.
- **Validation was optimistic.** Validation accuracy (99.29%) is higher than test accuracy (95.00%). Validation images come from the same pool as the training images, while the test set is a harder, more honest check.
- **The weak spot is glioma recall (81.75%).** The model rarely says "glioma" wrongly (precision 99.7%), but it misses about 18% of gliomas: 45 were labelled meningioma, 26 "no tumor" and 2 pituitary. Missing a tumor is the most serious kind of error.
- **Grad-CAM** shows the model mostly focuses on regions inside the brain, not on the background or image borders, in the examples inspected. Missed gliomas show either diffuse attention or a confident confusion with meningioma.
- **Confidence is not calibrated.** The model is often 99-100% confident, including on some wrong predictions, so a simple confidence threshold would not catch every error.

![Grad-CAM examples](outputs/gradcam_examples.png)

## Method

- **Data:** Brain Tumor MRI Dataset (Kaggle, by Masoud Nickparvar), a compilation of public sources: 5,600 training and 1,600 test images, perfectly balanced (1,400 / 400 per class).
- **Split:** 15% of `Training` is held out for validation (fixed seed, identical for every model). `Testing` is untouched until the final evaluation.
- **Preprocessing:** resize to 224×224, ImageNet normalization. Training augmentation: horizontal flip, rotation (±10°), brightness/contrast jitter.
- **Training:** ImageNet-pretrained backbone with a new 4-class head, AdamW (lr 1e-4, weight decay 1e-4), cosine learning-rate schedule, batch size 32, early stopping (patience 4), seed 42. The from-scratch CNN uses lr 1e-3.
- **Evaluation:** accuracy, macro F1, per-class precision/recall, confusion matrix.
- **Explainability:** Grad-CAM on the last convolutional block.

## Project structure

```
├── app.py                  # Streamlit demo (upload MRI -> prediction + Grad-CAM)
├── explore_data.py         # dataset statistics and sample images
├── check_data.py           # sanity check of the data pipeline
├── check_model.py          # sanity check of the model
├── visualize_gradcam.py    # Grad-CAM examples (correct vs missed cases)
├── compare.py              # comparison table and chart across models
├── requirements.txt
└── src/
    ├── data.py             # datasets, transforms, loaders
    ├── models.py           # ResNet50, EfficientNet-B0, DenseNet121, simple CNN
    ├── train.py            # training loop
    ├── evaluate.py         # test-set evaluation
    └── gradcam.py          # Grad-CAM implementation
```

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

1. Download the **Brain Tumor MRI Dataset** from Kaggle and place it as `data/Training/<class>/` and `data/Testing/<class>/`.
2. Train (a GPU is strongly recommended, e.g. a free Google Colab T4):
   ```bash
   python -m src.train --model resnet50 --epochs 12
   ```
   Other models: `efficientnet_b0`, `densenet121`, `simple_cnn`.
3. Evaluate on the test set:
   ```bash
   python -m src.evaluate --model resnet50
   ```
4. Grad-CAM examples and demo app:
   ```bash
   python visualize_gradcam.py
   streamlit run app.py
   ```

Model weights are not stored in this repository (file size). Training ResNet50 takes about 10 minutes on a Colab T4.

## Limitations

- Only 4 classes: any other image (even a non-MRI picture) is still assigned to one of them.
- The dataset merges several sources and may contain scanner/source biases or near-duplicate images, so these scores should not be read as clinical performance.
- Slices are classified individually, with no patient-level or 3D context.
- Grad-CAM from the last block is coarse (low resolution) and explains the *predicted* class, not the true lesion location.

## Credits

Dataset: *Brain Tumor MRI Dataset* by Masoud Nickparvar ( on Kaggle). Pretrained weights: torchvision (ImageNet).
