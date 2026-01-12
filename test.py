import cv2
from ultralytics import YOLO
import time

# Load trained model
model = YOLO('runs/classify/train/weights/best.pt')

# Auto-detect camera
def find_camera():
    print("Searching for cameras...")
    available = []
    for i in range(5):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                h, w = frame.shape[:2]
                print(f"  Camera {i}: {w}x{h} ✓")
                available.append((i, w, h))
            cap.release()
    
    if not available:
        print("No cameras found!")
        return None
    
    best = max(available, key=lambda x: x[1] * x[2])
    print(f"\nUsing Camera {best[0]} ({best[1]}x{best[2]})")
    return best[0]

camera_index = find_camera()
if camera_index is None:
    exit()

cap = cv2.VideoCapture(camera_index)
print("Press 'q' to quit")

# Stable prediction variables
last_prediction_time = 0
prediction_interval = 1
stable_label = "Waiting..."
stable_confidence = 0
stable_color = (255, 255, 255)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    h, w = frame.shape[:2]
    
    # Detection zone (80% of window)
    box_w = int(w * 0.8)
    box_h = int(h * 0.8)
    x1 = (w - box_w) // 2
    y1 = (h - box_h) // 2
    x2 = x1 + box_w
    y2 = y1 + box_h
    
    current_time = time.time()
    if current_time - last_prediction_time > prediction_interval:
        roi = frame[y1:y2, x1:x2]
        results = model(roi, verbose=False)
        
        probs = results[0].probs
        stable_label = model.names[probs.top1]
        stable_confidence = probs.top1conf.item() * 100
        stable_color = (0, 255, 0) if stable_confidence > 70 else (0, 255, 255)
        last_prediction_time = current_time
    
    cv2.rectangle(frame, (x1, y1), (x2, y2), stable_color, 3)
    cv2.putText(frame, "Place item here", (x1, y1 - 15), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    text = f"{stable_label}: {stable_confidence:.1f}%"
    text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 2, 4)[0]
    text_x = (w - text_size[0]) // 2
    
    cv2.rectangle(frame, (text_x - 10, h - 80), (text_x + text_size[0] + 10, h - 20), (0, 0, 0), -1)
    cv2.putText(frame, text, (text_x, h - 35), 
                cv2.FONT_HERSHEY_SIMPLEX, 2, stable_color, 4)
    
    classes = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
    for i, cls in enumerate(classes):
        cv2.putText(frame, f"{i}: {cls}", (w - 150, 30 + i * 25), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    cv2.imshow('Smart Bin - YOLOv8', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()