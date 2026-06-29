import cv2
from ultralytics import YOLO

model = YOLO("runs/detect/train-2/weights/best.pt")

results = model("teste.jpeg", conf=0.5, iou=0.5)

annotated = results[0].plot(line_width=1, font_size=8)
cv2.imwrite("resultado.jpg", annotated)

for box in results[0].boxes:
    cls = int(box.cls[0])
    conf = float(box.conf[0])
    print(f"Classe: {model.names[cls]} | Confiança: {conf:.2f}")

print("Resultado salvo em resultado.jpg")