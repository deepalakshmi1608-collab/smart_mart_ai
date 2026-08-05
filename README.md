# SmartMart AI Bill 🛒

An AI-powered self-checkout prototype. Upload a photo of products, and the app detects them using **YOLOv8 object detection**, matches each detection to a price list, and generates a downloadable **PDF bill** automatically.

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![Flask](https://img.shields.io/badge/flask-backend-black)
![YOLOv8](https://img.shields.io/badge/YOLOv8-object%20detection-purple)
![License](https://img.shields.io/badge/license-MIT-green)

## Overview

SmartMart AI Bill simulates a smart-cart / self-checkout system: a customer places items in front of a camera (or uploads a photo), the app detects which products are present and how many of each, looks up prices from a product catalog, and generates an itemized PDF receipt with a grand total — no barcode scanning required.

## How It Works

1. User uploads an image via the web UI.
2. The image is decoded with OpenCV and passed to a **YOLOv8** model.
3. Detected object classes are counted (e.g. 2× Coke, 1× Dairy Milk).
4. Each detected class ID is matched to a row in `products.csv` (name + price).
5. A PDF bill is generated with **ReportLab** — itemized quantities, per-item totals, and a grand total — and returned to the user as a download.

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Flask |
| Object Detection | YOLOv8 (`ultralytics`) |
| Image Processing | OpenCV, NumPy |
| Product/Price Data | Pandas + CSV |
| PDF Generation | ReportLab |

## Project Structure

```
smartmart-ai-bill/
├── app.py                  # Flask app: routes, detection, PDF generation
├── requirements.txt
├── products.csv             # name,price catalog (class-index aligned)
├── templates/
│   └── index.html            # upload UI
├── static/                  # CSS/JS/images for the UI (if any)
├── models/
│   └── yolov8n.pt            # placeholder pretrained weights (see note below)
├── sample_output/
├── screenshots/
└── README.md
```

## ⚠️ Important Note on the Model

`app.py` is written to load a **custom-trained** model from `runs/detect/train2/weights/best.pt` — i.e. a YOLOv8 model trained specifically on this store's products (Coke, Dairy Milk, Good Day, Lay's, Maggi).

The `models/yolov8n.pt` included in this repo is the **stock pretrained YOLOv8n model** (trained on the general-purpose COCO dataset — people, cars, animals, everyday objects). It does **not** know these five products and is included only as a placeholder so the app runs end-to-end without erroring.

To get real product detection working:
1. Collect and label photos of your products (e.g. with [Roboflow](https://roboflow.com) or [LabelImg](https://github.com/heartexlab/labelImg))
2. Train a YOLOv8 model on that dataset (`yolo train data=your_data.yaml model=yolov8n.pt`)
3. Place the resulting `best.pt` at `runs/detect/train2/weights/best.pt` (or update the path in `app.py`)
4. Make sure your training class order matches the row order in `products.csv`

## Products & Pricing

| Product | Price (₹) |
|---|---|
| Coke | 40 |
| Dairy Milk | 30 |
| Good Day | 20 |
| Lay's | 20 |
| Maggi | 15 |

(Edit `products.csv` to change products/prices — row order must match your trained model's class order.)

## Installation

```bash
git clone https://github.com/<your-username>/smartmart-ai-bill.git
cd smartmart-ai-bill
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
python app.py
```

Open `http://localhost:5000` in your browser, upload a product image, and download the generated PDF bill.

## Sample Output

See [`sample_output/`](sample_output/).

## Screenshots

See [`screenshots/`](screenshots/).

## License

MIT — see [LICENSE](LICENSE).
