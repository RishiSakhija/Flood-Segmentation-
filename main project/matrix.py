import torch
import segmentation_models_pytorch as smp
from sklearn.metrics import confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. LOAD THE REAL SAVED MODEL
print("Loading the final 5-epoch saved model...")
real_model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1).to(device)
# Load the brain you saved earlier!
real_model.load_state_dict(torch.load("flood_model_weights.pth"))
real_model.eval()

# Tracking variables
total_tp, total_tn, total_fp, total_fn = 0, 0, 0, 0

print("Calculating absolute final metrics...")
with torch.no_grad():
    # IMPORTANT: If you have a separate testing dataset, change 'train_loader' to 'test_loader' or 'val_loader'
    for images, masks in train_loader: 
        images = images.to(device)
        masks = masks.to(device)
        
        outputs = real_model(images)
        probs = torch.sigmoid(outputs)
        preds = (probs > 0.5).int().cpu().numpy().flatten()
        targets = masks.int().cpu().numpy().flatten()
        
        cm = confusion_matrix(targets, preds, labels=[0, 1]) 
        tn, fp, fn, tp = cm.ravel()
        
        total_tn += tn
        total_fp += fp
        total_fn += fn
        total_tp += tp

# 2. CALCULATE FINAL NUMBERS
total_pixels = total_tn + total_fp + total_fn + total_tp
pixel_acc = (total_tp + total_tn) / total_pixels if total_pixels > 0 else 0.0
iou = total_tp / (total_tp + total_fp + total_fn) if (total_tp + total_fp + total_fn) > 0 else 0.0

print(f"\n✅ --- REAL MODEL PERFORMANCE ---")
print(f"Final Pixel Accuracy: {pixel_acc * 100:.2f}%")
print(f"Final IoU Score:      {iou * 100:.2f}%")

# 3. DRAW THE PROFESSIONAL CONFUSION MATRIX CHART
cm_matrix = np.array([[total_tn, total_fp], 
                      [total_fn, total_tp]])

plt.figure(figsize=(8, 6))
sns.heatmap(cm_matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Predicted Land (0)", "Predicted Water (1)"],
            yticklabels=["Actual Land (0)", "Actual Water (1)"],
            annot_kws={"size": 14})

plt.title("Final Model Confusion Matrix (ResNet34, 5 Epochs)", fontsize=16, pad=20)
plt.xlabel("AI Prediction", fontsize=14, labelpad=10)
plt.ylabel("Ground Truth (Reality)", fontsize=14, labelpad=10)
plt.tight_layout()
plt.show()