# Road Segmentation from Aerial Images

U-Net with a ResNet34 encoder that marks road pixels in aerial photos.
Trained in Google Colab (PyTorch), converted to ONNX, and served as a static web app on GitHub Pages.

**Live demo:** https://YOUR-USERNAME.github.io/road-segmentation/

## Architecture

Google Drive (dataset) → Google Colab GPU (training) → ONNX export → GitHub (storage) → GitHub Pages (hosting) → browser (inference)

## Results

| Split | Pixel accuracy |
|---|---|
| Train | 97.03% |
| Validation | 95.86% |
| Test | 97.38% |

Road pixels are a small share of each image, so pixel accuracy alone overstates quality.

## Dataset

1108 training, 14 validation and 49 test aerial images with road masks. Input size 512×512, 15 epochs, Adam, binary cross-entropy.

## Files

- `index.html` – web interface
- `model/` – trained model, split into parts
- `export_model_colab.py` – converts `best_model.pth` for the web
- `cvprojectfinal.ipynb` – training notebook
