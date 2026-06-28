# Cardiomegaly Detection from Chest X-rays — Baseline CNN vs. DenseNet121 Transfer Learning

Binary classification of **Cardiomegaly vs. No Finding** on 224×224 chest X-ray images, comparing two approaches:

1. A **baseline CNN trained from scratch** (TensorFlow / Keras)
2. An **off-the-shelf DenseNet121 transfer-learning** model with a frozen NIH-pretrained backbone (PyTorch / TorchXRayVision)

The goal is to evaluate whether transfer learning from a large chest X-ray corpus outperforms a compact CNN trained from scratch on a small, balanced dataset — with a clinical emphasis on **recall** (minimising missed cardiomegaly cases).

> Coursework project for **CN7023 — AI & Machine Vision**, MSc Artificial Intelligence, University of East London.

---

## Results at a glance

Evaluated once on a held-out, balanced test set (100 Cardiomegaly / 100 No Finding).

| Metric                  | Baseline CNN | DenseNet121 (transfer) |
| ----------------------- | :----------: | :--------------------: |
| ROC–AUC                 | 0.780        | **0.881**              |
| Recall (sensitivity)    | 0.651        | **0.790**              |
| Precision               | 0.673        | **0.775**              |
| Accuracy                | 0.670        | **0.780**              |
| F1 (Cardiomegaly)       | 0.680        | **0.781**              |
| Test loss               | 1.333        | **0.421**              |

**Confusion matrices (test set, n = 200):**

| | Baseline CNN | DenseNet121 |
| --- | :---: | :---: |
| True Positives | 70 | **80** |
| False Negatives (missed cases) | 30 | **20** |
| False Positives | 36 | **25** |
| True Negatives | 64 | **75** |

DenseNet121 reduced **missed cardiomegaly cases (false negatives) from 30 → 20** and **false alarms (false positives) from 36 → 25**, while training only ~1,000 parameters versus ~826,000 for the baseline. From a screening perspective, the reduction in false negatives is the most clinically meaningful gain — a missed enlargement is more costly than a false alarm that can be ruled out on follow-up.

---

## Dataset

Single-channel (grayscale) chest X-rays resized to **224 × 224**, organised into class subfolders and split into balanced sets:

| Split      | Cardiomegaly | No Finding | Total |
| ---------- | :----------: | :--------: | :---: |
| Train      | 800          | 800        | 1600  |
| Validation | 192          | 192        | 384   |
| Test       | 100          | 100        | 200   |

Expected directory layout:

```
resized_224/
├── train/
│   ├── Cardiomegaly/
│   └── No Finding/
├── validation/
│   ├── Cardiomegaly/
│   └── No Finding/
└── test/
    ├── Cardiomegaly/
    └── No Finding/
```

> ⚠️ **The image data is not included in this repository** (medical imaging data; size and licensing). Point the notebook path variables at your own copy of the dataset. Cardiomegaly is treated as the **positive clinical class** throughout for consistent recall/precision reporting.

### ⚠️ Class-index note (read before reproducing)

The two pipelines map the classes differently — this is intentional but easy to trip over:

- **Baseline (Keras `flow_from_directory`)** maps alphabetically → `Cardiomegaly = 0`, `No Finding = 1`. F1 is computed with `pos_label=0`.
- **DenseNet121 (custom `Dataset`)** forces → `No Finding = 0`, `Cardiomegaly = 1`.

Both report Cardiomegaly as the positive class; just be aware of the indexing when reading raw confusion-matrix outputs.

---

## Methodology

### 1. Baseline CNN (from scratch) — `notebooks/baseline_cnn.ipynb`

- **Framework:** TensorFlow / Keras
- **Input:** `(224, 224, 1)` grayscale, rescaled `1/255`
- **Augmentation:** rotation ±15°, zoom 0.2, brightness (0.95–1.0), **no horizontal flip** (avoids implausible left/right anatomical inversion)
- **Architecture:** 3 × [Conv2D → BatchNorm → MaxPool] (16 → 32 → 64 filters) → Flatten → Dense(16) → Dense(1, sigmoid), L2 regularisation throughout
- **Training:** Adam (lr `3e-5`), binary cross-entropy, batch size 64, up to 50 epochs
- **Callbacks:** EarlyStopping (val_loss, patience 8, restore best weights) + ReduceLROnPlateau
- **Params:** ~826K total / ~826K trainable

### 2. DenseNet121 transfer learning (off-the-shelf) — `notebooks/densenet121_transfer.ipynb`

- **Framework:** PyTorch + [TorchXRayVision](https://github.com/mlmed/torchxrayvision)
- **Backbone:** `densenet121-res224-nih` (pretrained on NIH ChestX-ray), **frozen**
- **Head:** `base.features(x)` → ReLU → AdaptiveAvgPool2d(1×1) → Flatten → Linear(1024 → 1) logits
- **Preprocessing:** TorchXRayVision `XRayCenterCrop` + `XRayResizer(224)`, normalised to chest-X-ray range — **no augmentation**
- **Training:** AdamW (lr `3e-4`, weight decay `1e-4`), `BCEWithLogitsLoss`, batch size 16, 10 epochs
- **Params:** ~6.97M total / **only ~1,025 trainable** (classification head)

### Evaluation

Accuracy, Recall (sensitivity), Precision, ROC–AUC, F1, and a confusion matrix. Validation is monitored each epoch; the test set is evaluated **once** at the end to avoid leakage. Recall is prioritised given the clinical cost of missed positives.

---

## Repository structure

```
cardiomegaly-detection/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── notebooks/
│   ├── baseline_cnn.ipynb          # Keras CNN trained from scratch
│   └── densenet121_transfer.ipynb  # PyTorch + TorchXRayVision transfer learning
├── report/
│   └── CN7023_cardiomegaly_report.pdf
└── results/
    └── metrics.md                  # full metrics + per-epoch summary
```

---

## How to run

Both notebooks were developed in **Google Colab** with the dataset on Google Drive. To run them, update the path variables (`train_dir`, `val_dir`, `test_dir`) to point at your dataset, then run top to bottom.

```bash
# Clone
git clone https://github.com/<your-username>/cardiomegaly-detection.git
cd cardiomegaly-detection

# (Optional) virtual environment
python -m venv .venv && source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

> The baseline (TensorFlow) and the transfer-learning model (PyTorch) use different deep-learning stacks. If you only want to run one notebook, install just the relevant block from `requirements.txt`.

---

## Key takeaways

- **Transfer learning won decisively.** With a frozen NIH-pretrained backbone and a single trainable linear layer, DenseNet121 beat the from-scratch CNN on every metric while training ~800× fewer parameters.
- **Recall is the metric that matters clinically.** Fewer false negatives means fewer missed enlargements — the headline result of this study.
- **The baseline was data- and compute-hungry.** It needed 50 epochs and augmentation just to converge to a weaker result, and showed mild overfitting in later epochs.
- **Caveats:** cardiomegaly on X-ray is an *indirect* indicator (affected by projection and positioning), evaluation used a single dataset, and external validity across scanners/demographics is untested. Probability calibration and interpretability (e.g. Grad-CAM) are natural next steps before any deployment.

---

## References

Selected key references (full list in the report):

- Huang et al. (2017) — *Densely Connected Convolutional Networks* (DenseNet)
- Rajpurkar et al. (2017) — *CheXNet*
- Cohen et al. (2022) — *TorchXRayVision*
- Pan & Yang (2010) — *A Survey on Transfer Learning*
- Shin et al. (2016) — *CNN architectures, dataset characteristics and transfer learning*
- Sogancioglu, Murphy & Calli (2020) — *Cardiomegaly detection: segmentation vs. classification*

---

## Author

**Mohammed Nur** — MSc Artificial Intelligence, University of East London
Module: CN7023 — AI & Machine Vision

## License

Released under the [MIT License](LICENSE). The dataset and any pretrained NIH weights are subject to their own respective licences.
