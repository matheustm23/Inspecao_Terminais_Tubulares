import cv2
from ultralytics import YOLO

model = YOLO("runs/detect/train-2/weights/best.pt")

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
cap.set(cv2.CAP_PROP_FOCUS, 50)

while True:
    ret, frame = cap.read()

    if not ret:
        print("Sem sinal")
        break

    results = model(frame, conf=0.5, iou=0.5)
    annotated_frame = results[0].plot(line_width=1, font_size=8)

    cv2.imshow("YOLO Terminais", annotated_frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('+'):
        current = cap.get(cv2.CAP_PROP_FOCUS)
        cap.set(cv2.CAP_PROP_FOCUS, min(current + 5, 255))
        print(f"Foco: {cap.get(cv2.CAP_PROP_FOCUS)}")
    elif key == ord('-'):
        current = cap.get(cv2.CAP_PROP_FOCUS)
        cap.set(cv2.CAP_PROP_FOCUS, max(current - 5, 0))
        print(f"Foco: {cap.get(cv2.CAP_PROP_FOCUS)}")

cap.release()
cv2.destroyAllWindows()