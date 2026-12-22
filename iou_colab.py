# Optional but recommended: run after your dataset and model cells.
# Pixel accuracy looks high because most pixels are not road. IoU and F1 are fairer.
model.load_state_dict(torch.load('/content/drive/MyDrive/best_model.pth'))
model.eval()
tp = fp = fn = 0
with torch.no_grad():
    for images, masks in test_loader:
        pred  = model(images.to(DEVICE)).cpu() > 0.5
        truth = masks > 0.5
        tp += (pred & truth).sum().item()
        fp += (pred & ~truth).sum().item()
        fn += (~pred & truth).sum().item()

print(f"Road IoU : {tp / (tp + fp + fn) * 100:.2f}%")
print(f"Precision: {tp / (tp + fp) * 100:.2f}%")
print(f"Recall   : {tp / (tp + fn) * 100:.2f}%")
print(f"F1 / Dice: {2 * tp / (2 * tp + fp + fn) * 100:.2f}%")
