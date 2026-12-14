# Forest Segmentation and Deforestation Detection

A Streamlit demo that accepts a forest or satellite image and applies a pixel-level segmentation model. The app resizes the image to 256 × 256, normalizes pixel values, predicts a mask, overlays predicted deforested pixels in red, and reports the share of pixels classified as deforested.

![Image segmentation workflow](docs/overview.svg)

## How it works

1. Upload a JPG or PNG image.
2. The app converts it to RGB, resizes it, and scales pixel values to the 0–1 range.
3. A Keras segmentation model predicts a binary mask; the app thresholds predictions at 0.5.
4. The mask is resized to the uploaded image dimensions. Pixels labeled as deforested are shown in red.
5. The app reports the percentage of pixels labeled as deforested.

The reported percentage is a pixel proportion, not a measurement of real-world land area. Results depend on the trained model and the input image; this demo should not be treated as authoritative environmental data.

## Run locally

Requires Python 3 and the packages in `requirements.txt` (TensorFlow may require a compatible Python version and platform).

```bash
git clone https://github.com/palakbaisla/deforestation_detection.git
cd deforestation_detection
python -m pip install -r requirements.txt
streamlit run application.py
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`). Upload a JPG or PNG to see the source image, red overlay, and pixel percentage.

## Model files required

The model weights are not included in this repository. `application.py` attempts to download `model.pkl` from a hard-coded Google Drive URL, but it also loads `forest_segmentation_unet.h5` from the project root for image prediction. Make sure the Drive link is valid and that the required `.h5` model file is available before running the app; the current code paths do not download that `.h5` file automatically.

`Major_Project.ipynb` contains the training workflow and saves the segmentation model as `forest_segmentation_unet.h5`. The notebook expects a forest image/mask dataset supplied separately.

## Project files

| File | Purpose |
| --- | --- |
| `application.py` | Streamlit upload, preprocessing, prediction, and visualization |
| `Major_Project.ipynb` | Model and dataset preparation notebook |
| `requirements.txt` | Python dependencies |
| `docs/overview.svg` | README workflow illustration |

## Technology

Python, Streamlit, TensorFlow/Keras, NumPy, Pillow, and OpenCV.
