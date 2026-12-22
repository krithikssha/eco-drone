from ultralytics import YOLO
import cv2

model = YOLO("models/best.pt")
result = model.predict("test.png")[0]
img = result.orig_img.copy()
boxes = result.boxes.xyxy.tolist()

if boxes:
    x1 = int(min(b[0] for b in boxes))
    y1 = int(min(b[1] for b in boxes))
    x2 = int(max(b[2] for b in boxes))
    y2 = int(max(b[3] for b in boxes))
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)
    cv2.putText(img, "waste_accumulation", (x1, max(y1 - 10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
else:
    print("No waste found")

cv2.imwrite("one_box.jpg", img)
print("Saved one_box.jpg")