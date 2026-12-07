# Clothing Image Classification and Error Analysis

> A comparison of three neural network designs (an MLP, VGG16 built from scratch and a pretrained VGG16) for classifying clothing photos into eight categories, with careful evaluation on an imbalanced dataset.

| | |
|---|---|
| **Unit** | ICT303, Assignment 1 (individual) |
| **Submitted** | October 2026 |
| **Problem type** | Multi-class image classification (8 classes) |
| **Dataset** | 3,467 training images, 382 validation images and 8 unlabelled test images |
| **Technology** | Python, PyTorch, scikit-learn, TensorBoard, Google Colab (NVIDIA T4 GPU) |
| **Best result** | Pretrained VGG16: **97.64% validation accuracy**, mAP 0.990 |

---

## 1. Task

The assignment required three models, each built, tuned, trained and compared on the same dataset:

1. a **Multilayer Perceptron (MLP)**
2. **VGG16 implemented from scratch**, layer by layer, without PyTorch's ready-made version
3. a **pretrained VGG16**, fine-tuned from ImageNet weights (transfer learning)

The submission had to include reusable Python modules and a Colab notebook explaining the design choices and how each hyperparameter affected performance.

## 2. Dataset challenge: class imbalance

| Class | Training images |
|---|---:|
| Tees | 1,055 |
| Shoes | 885 |
| Shirts | 291 |
| Jackets | 282 |
| Accessories | 265 |
| Knitwear | 248 |
| Jeans | 234 |
| Shorts | 207 |

The largest class (tees) has about five times as many images as the smallest (shorts), so overall accuracy can hide poor results on small classes. To account for this, I evaluated with **confusion matrices** and **per-class average precision (AP)**, summarised as **mean average precision (mAP)**, alongside accuracy. Because the validation set is small, I also reported the average over the final five epochs instead of relying on one best epoch.

## 3. Approach

- **Modular code design.** Separate `data.py`, `models.py`, `trainer.py` and `evaluate.py` modules, so the same training and evaluation code serves all three models.
- **Systematic tuning**, one factor at a time, with every run logged to TensorBoard and a results file:
  - **MLP:** 7 phases (baseline, image size, depth and width, learning rate, dropout, batch size, augmentation)
  - **VGG16 from scratch:** baseline, learning rate, image size and dropout
  - **Pretrained VGG16:** frozen features vs full fine-tuning
- **Final runs** used early stopping (patience 7) with a 60-epoch budget.

## 4. Results

| | MLP | VGG16 from scratch | Pretrained VGG16 |
|---|---:|---:|---:|
| Input size | 32 × 32 | 128 × 128 | 224 × 224 |
| Trainable parameters | 3.4M | 65.1M | 134.3M |
| Best validation accuracy | 89.79% | 93.46% | **97.64%** |
| Final-five validation accuracy | 89.27% | 92.09% | **96.86%** |
| mAP | 0.899 | 0.946 | **0.990** |
| Weakest class (AP) | knitwear (0.550) | knitwear (0.784) | knitwear (0.935) |
| Training time | 198 s | 646 s | 1,164 s |
| Peak GPU memory | not recorded | 2.08 GB | 6.79 GB |

## 5. Key findings

- **Transfer learning gave the best result.** Starting from ImageNet features beat training from scratch, at the cost of more computation.
- **Spatial structure matters.** On knitwear, the hardest class, recall rose from 44% (MLP) to 74% (VGG16) to 93% (pretrained VGG16). Convolutional features separated visually similar upper-body garments far better than a flattened MLP input.
- **Visual similarity mattered more than class size.** Shorts, the smallest class, scored a perfect AP of 1.000 with all three models.
- **Bigger is not automatically better.** Larger inputs and deeper MLPs did not always help, and each model needed a different learning rate.

## 6. Limitations and next steps

- Most settings were tested with a single seed.
- The small validation set was used both for tuning and for reporting.
- The test images are unlabelled.
- Resizing the original 300 × 432 images to squares distorts their aspect ratio.

Proposed next steps are repeating runs with several seeds, stronger augmentation, aspect-ratio-preserving preprocessing, learning-rate scheduling, and partial fine-tuning.

## 7. Folder contents

```
clothing-image-classification/
├── README.md
├── Question paper (open in browser).html            Assignment brief, readable in any browser
├── Question paper - ICT303 Assignment 1.ipynb       Original brief (Colab notebook)
├── Notebook and report (open in browser).html       ← start here: full report with all charts
├── Code/                                            Exactly as submitted
│   ├── ICT303_A1.ipynb                              Colab notebook (code and written report)
│   ├── data.py                                      Data loading and augmentation
│   ├── models.py                                    MLP and VGG16 implementations
│   ├── trainer.py                                   Reusable training loop with TensorBoard logging
│   └── evaluate.py                                  Confusion matrix, AP/mAP and prediction display
└── Dataset images/                                  train/, valid/ and test/ image folders
```

## 8. Running it

- **Quick look:** open `Notebook and report (open in browser).html`.
- **Reproduce in Google Colab:**
  1. Copy the files in `Code/` to `MyDrive/ICT303/A1/` in Google Drive.
  2. Rename `Dataset images` to `data`, compress it to `data.zip`, and upload it to the same folder.
  3. Open `ICT303_A1.ipynb` in Colab with a **T4 GPU** runtime and run all cells. Training runs only if `RUN_EXPERIMENTS = True`. Otherwise the saved results are used.
