# Full Results

## Test set (n = 200, balanced)

| Metric            | Baseline CNN | DenseNet121 (transfer) |
| ----------------- | :----------: | :--------------------: |
| ROC–AUC           | 0.7803       | 0.8810                 |
| Recall            | 0.6510       | 0.7900                 |
| Precision         | 0.6730       | 0.7750                 |
| Accuracy          | 0.6700       | 0.7800                 |
| F1 (Cardiomegaly) | 0.6796       | 0.7805                 |
| Loss              | 1.3330       | 0.4209                 |

## Confusion matrices (test set)

**Baseline CNN**

|               | Pred Cardiomegaly | Pred No Finding |
| ------------- | :---------------: | :-------------: |
| **Cardiomegaly** | 70 (TP)        | 30 (FN)         |
| **No Finding**   | 36 (FP)        | 64 (TN)         |

**DenseNet121**

|               | Pred No Finding | Pred Cardiomegaly |
| ------------- | :-------------: | :---------------: |
| **No Finding**   | 75 (TN)      | 25 (FP)           |
| **Cardiomegaly** | 20 (FN)      | 80 (TP)           |

## Training notes

### Baseline CNN (50 epochs)
- Early epochs unstable: validation recall ≈ 0 and accuracy ≈ 0.50, indicating the model initially struggled to learn discriminative features (most X-rays predicted as one class).
- Gradual improvement with longer training + augmentation; late-epoch validation recall frequently > 0.766.
- Mild overfitting in later epochs: training AUC/accuracy kept rising while validation metrics plateaued.

### DenseNet121 (10 epochs)
- Stable from the start: training loss ≈ 0.39, validation loss ≈ 0.41, both AUC curves ≈ 0.9 and closely aligned → no evidence of overfitting.
- Validation recall consistently high (often > 0.85); precision slightly lower but stable.
- Per-epoch validation AUC stayed in the ~0.889–0.896 band across all 10 epochs.

> Numbers transcribed from the CN7023 report and the two notebooks. Minor differences between the headline recall (Keras `model.evaluate`) and the confusion-matrix-derived recall arise from class-index conventions — see the class-index note in the main README.
