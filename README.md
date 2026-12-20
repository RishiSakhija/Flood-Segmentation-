# Automated UAV-Based Flood Inundation Mapping

**Objective:** Pixel-level flood segmentation using U-Net with a pre-trained ResNet-18 encoder, trained to provide real-time flood coverage metrics for emergency responders and civil engineers.

---

## Key Features

- **Pixel-level RGB flood segmentation** using U-Net architecture
- **Transfer learning** with ImageNet-pretrained ResNet-18 encoder for small-dataset adaptation (290 image pairs)
- **Hybrid (BCE + Dice) loss optimization** — balances pixel-wise stability with overlap maximization, minimizing critical False Negatives
- **Interactive web dashboard** (Streamlit) for real-time flood coverage metrics and binary mask visualization
- **3-loss ablation study** to validate hybrid loss for disaster-response prioritization

---

## Model Architecture & Ablation Study

The table below compares three loss-function configurations using ResNet-18 + U-Net trained for 5 epochs on the UAV flood dataset (290 image pairs). Metrics reported: Pixel Accuracy, IoU Score, and False Negatives (missed water pixels).

| Loss Function   | Pixel Accuracy | IoU Score | Missed Water (FN) |
|-----------------|:--------------:|:---------:|:-----------------:|
| **Pure BCE**    |      91.03%    |   79.57%  |        968,269    |
| **Pure Dice**   |      88.72%    |   76.25%  |        747,552    |
| **Hybrid (BCE+Dice)** |   89.80% |   78.36%  |        548,801    |

**Verdict:** The **Hybrid Loss** is optimal for flood-response applications, as it aggressively minimizes False Negatives (missed flood water) while maintaining robust boundary detection, at a small cost to raw accuracy.

---

## Repository Structure

```text
.
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── main project/
│   ├── app.py              # Streamlit web app for live inference
│   ├── matrix.py           # Metrics calculation & confusion matrix plot
│   └── flood_model_weights.pth  # Trained model weights (hosted via GitHub Releases)
├── notebooks/
│   ├── phase-1-model-training (1).ipynb  # Backbone ablation (ResNet18/34/50)
│   ├── phase-2-loss-function (1).ipynb  # Loss ablation (Pure BCE / Pure Dice / Hybrid)
│   └── phase-3-training (1).ipynb       # 50-epoch training & learning curves
└── Testing raw images/       # Bulk raw UAV footage (not tracked; use samples/ for demos)
```

---

## Quickstart & Usage

```bash
# 1. Clone the repository
git clone https://github.com/RishiSakhija/Flood-Segmentation-.git

# 2. Enter the project directory
cd Flood-Segmentation-

# 3. Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt

# 5. Download model weights from GitHub Releases
#    (replace `v1.0.0` with the latest release tag)
wget https://github.com/RishiSakhija/Flood-Segmentation-/releases/download/v1.0.0/flood_model_weights.pth

# 6. Run the Streamlit dashboard
streamlit run main project/app.py

# 7. (Optional) Run metrics evaluation
python main project/matrix.py
```

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.