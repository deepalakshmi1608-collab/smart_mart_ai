from flask import Flask, render_template, request, send_file
from ultralytics import YOLO
import cv2
import numpy as np
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
import io
from collections import Counter

app = Flask(__name__)

# Load model and products
try:
    model = YOLO("runs/detect/train2/weights/best.pt")  # 🔥 UPDATE THIS
    products_df = pd.read_csv("products.csv")
    print("✅ Model & products loaded!")
except Exception as e:
    print(f"❌ Error loading: {e}")
    model = None
    products_df = None


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/detect', methods=['POST'])
def detect():
    if model is None or products_df is None:
        return "❌ Model/products not loaded!", 500

    file = request.files['image']
    nparr = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    results = model(img, conf=0.25)

    detected_classes = []

    for r in results:
        if r.boxes is not None:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                print(f"Detected class={cls_id}, conf={conf:.2f}")

                if conf > 0.25:
                    detected_classes.append(cls_id)

    # Count quantities
    counts = Counter(detected_classes)

    cart = []
    for cls_id, qty in counts.items():
        if cls_id < len(products_df):
            product = products_df.iloc[cls_id]
            cart.append({
                'name': product['name'],
                'price': float(product['price']),
                'qty': qty,
                'total': float(product['price']) * qty
            })

    # Generate PDF
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    story = []
    styles = getSampleStyleSheet()

    story.append(Paragraph("🛒 SmartMart AI Bill", styles['Title']))
    story.append(Spacer(1, 12))

    if cart:
        data = [['Item', 'Qty', 'Price (₹)', 'Total (₹)']]

        grand_total = 0
        for item in cart:
            data.append([
                item['name'],
                str(item['qty']),
                f"{item['price']:.0f}",
                f"{item['total']:.0f}"
            ])
            grand_total += item['total']

        table = Table(data)
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), '#00ff00'),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold')
        ]))

        story.append(table)
        story.append(Spacer(1, 12))
        story.append(Paragraph(f"<b>Grand Total: ₹{grand_total:.0f}</b>", styles['Heading2']))

    else:
        story.append(Paragraph("❌ No products detected.<br/>Try closer photo with better lighting.", styles['Normal']))

    doc.build(story)
    buffer.seek(0)

    return send_file(buffer, as_attachment=True, download_name="smartmart_bill.pdf")


if __name__ == '__main__':
    app.run(debug=True)