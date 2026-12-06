# Breast Cancer Diagnosis Prediction Web App

A Python Flask web application that predicts whether a breast tumor is **Malignant** or **Benign** using a Random Forest classifier trained on the Wisconsin Diagnostic Breast Cancer dataset (`code/code/static/dataset/data.csv`).

## Features

- **Manual Clinical Feature Entry (`/entries`):** Enter the 30 tumor measurements (`mean`, `se`, and `worst` values for radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension) to generate a prediction and save entries to `static/files/manual_entries.csv`.
- **OCR Report Image Extraction (`/upload` -> `/show`):** Upload a lab report image (`static/uploads/image.png`), extract text via Tesseract OCR (`pytesseract` in `image_to_text.py`), parse numeric features via regex (`text_to_csv.py`), review/edit extracted values in the browser (`display.html`), and run prediction.
- **Machine Learning Model (`implementation.py`, `random_forest.py`):** Preprocesses `data.csv` (`569` samples, `30` features) with `LabelEncoder`, an `80/20` train/test split, `StandardScaler`, and `RandomForestClassifier(n_estimators=100)`.

## Project Structure

```text
code/code/
├── app.py                  # Flask server and routes
├── implementation.py       # Data preprocessing, Random Forest training & prediction
├── random_forest.py        # Random Forest model accuracy evaluation
├── image_to_text.py        # Tesseract OCR text extraction from uploaded images
├── text_to_csv.py          # Regex numeric extraction from OCR text to CSV
├── static/
│   ├── dataset/data.csv    # Wisconsin Diagnostic Breast Cancer dataset
│   ├── files/              # Intermediate OCR text and CSV files
│   └── uploads/            # Uploaded report images
└── templates/              # Bootstrap HTML templates (home, entries, upload, display, result, etc.)
```

## Getting Started

### Prerequisites

- Python 3.x
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) installed and available on your system `PATH` (required for image upload OCR)
- Python packages: `flask`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `pillow`, `pytesseract`

### Running Locally

> **Note:** Run from inside `code/code/` because the application uses relative paths to `static/`.

```bash
cd code/code
pip install flask scikit-learn pandas numpy matplotlib pillow pytesseract
python app.py
```

Then open the local URL printed by Flask (typically `http://127.0.0.1:5000`) in your browser.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
