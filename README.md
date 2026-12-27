# Brain MRI Tumor Classification with Explainable AI

Deep learning pipeline that classifies brain MRI slices into 4 classes (**glioma, meningioma, pituitary tumor, no tumor**), compares four CNN architectures, and explains predictions with **Grad-CAM** heatmaps. Includes a Streamlit demo app.

> Educational project. Not a medical device and not validated for clinical use.

## Results (test set, 1,600 images)

| Model | Test accuracy | Macro F1 | Glioma recall | Params (M) | Train time (T4 GPU) |
|---|---|---|---|---|---|
| ResNet50 (fine-tuned) | 95.06% | 0.9495 | 82.00% | 23.5 | 10.8 min |
| EfficientNet-B0 | 95.19% | 0.9508 | 82.25% | 4.0 | 7.8 min |
| DenseNet121 | 95.31% | 0.9520 | 82.50% | 7.0 | 11.0 min |
| Simple CNN (from scratch) | 81.25% | 0.8088 | 60.75% | 0.4 | 6.6 min |

![Model comparison](outputs/comparison.png)

ResNet50 (used by the demo app), per class:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| glioma | 0.9970 | 0.8200 | 0.8999 |
| meningioma | 0.8962 | 0.9925 | 0.9419 |
| notumor | 0.9340 | 0.9900 | 0.9612 |
| pituitary | 0.9901 | 1.0000 | 0.9950 |

![Confusion matrix](outputs/confusion_matrix_resnet50.png)
![Training curves](outputs/training_curves_resnet50.png)

## Key findings

- **Transfer learning helps a lot.** The pretrained models reach about 95% test accuracy, against 81% for the simple CNN (which was still improving at the last epoch).
- **The pretrained models are practically tied.** They differ by only a few test images. EfficientNet-B0 is the most attractive for deployment: about 6 times smaller than ResNet50.
- **The weak spot is glioma recall (about 82%).** All three pretrained models miss close to 18% of gliomas. Missing a tumor is the most serious kind of error.
- **Validation was optimistic.** ResNet50 reached 99.29% on validation but 95.06% on test.

## Grad-CAM (ResNet50)

![Grad-CAM examples](outputs/gradcam_examples.png)

## Method

- **Data:** Brain Tumor MRI Dataset (Kaggle, by Masoud Nickparvar): 5,600 training and 1,600 test images, balanced (1,400 / 400 per class).
- **Split:** 15% of `Training` is held out for validation (fixed seed, identical for every model). `Testing` is used only for evaluation.
- **Preprocessing:** resize to 224×224, ImageNet normalization. Training augmentation: horizontal flip, rotation (±10°), brightness/contrast jitter.
- **Training:** new 4-class head with dropout 0.3, AdamW (lr 1e-4, 1e-3 for the simple CNN; weight decay 1e-4), cosine schedule, batch size 32, up to 12 epochs with early stopping (patience 4), seed 42.
- **Evaluation:** accuracy, macro F1, per-class precision/recall, confusion matrix.

## Project structure

```
├── app.py                  # Streamlit demo (upload MRI -> prediction + Grad-CAM)
├── compare.py              # comparison table and chart across models
├── explore_data.py         # dataset statistics and sample images
├── check_data.py           # sanity check of the data pipeline
├── check_model.py          # sanity check of the model
├── visualize_gradcam.py    # Grad-CAM examples (correct vs missed cases)
├── requirements.txt
└── src/
    ├── data.py             # datasets, transforms, loaders
    ├── models.py           # the four architectures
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

1. Download the dataset from Kaggle and place it as `data/Training/<class>/` and `data/Testing/<class>/`.
2. Train and evaluate (GPU recommended). Models: `resnet50`, `efficientnet_b0`, `densenet121`, `simple_cnn`.
   ```bash
   python -m src.train --model resnet50 --epochs 12
   python -m src.evaluate --model resnet50
   ```
3. Compare, visualize and run the app:
   ```bash
   python compare.py
   python visualize_gradcam.py
   streamlit run app.py
   ```

Model weights are not stored in this repository (file size).

## Limitations

- Only 4 classes: any other image is still assigned to one of them.
- The dataset merges several sources and may contain biases or near-duplicate images, so these scores are not clinical performance.
- Slices are classified individually, with no patient-level or 3D context.
- Grad-CAM is coarse and explains the *predicted* class, not the true lesion location.