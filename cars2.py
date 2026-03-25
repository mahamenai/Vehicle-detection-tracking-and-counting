import cv2 as cv
import numpy as np
from ultralytics import YOLO
from sort import Sort

model = YOLO("yolov8s.pt")
cap = cv.VideoCapture('cars.mp4')

out_width  = int(cap.get(cv.CAP_PROP_FRAME_WIDTH) * 0.4)
out_height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT) * 0.4)

out = cv.VideoWriter('output.mp4', cv.VideoWriter_fourcc(*'mp4v'), cap.get(cv.CAP_PROP_FPS), (out_width, out_height))

VEHICLE_CLASSES = [2, 3, 5, 7]
line_y      = 250
line_x1     = 130
line_x2     = 600
offset      = 10
car_count   = 0
counted_ids = set()

tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

def rescaleFrame(frame, scale=0.4):
    width  = int(frame.shape[1] * scale)
    height = int(frame.shape[0] * scale)
    return cv.resize(frame, (width, height), interpolation=cv.INTER_AREA)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = rescaleFrame(frame)

    results = model(frame, verbose=False)[0]

    detections = []
    for box, cls, conf in zip(results.boxes.xyxy, results.boxes.cls, results.boxes.conf):
        if int(cls) in VEHICLE_CLASSES:
            x1, y1, x2, y2 = box.tolist()
            detections.append([x1, y1, x2, y2, float(conf)])

    detections = np.array(detections) if detections else np.empty((0, 5))
    tracked    = tracker.update(detections)

    for t in tracked:
        x1, y1, x2, y2, track_id = map(int, t)
        center_y = (y1 + y2) // 2

        if line_y - offset < center_y < line_y + offset and track_id not in counted_ids:
            car_count += 1
            counted_ids.add(track_id)

        cv.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv.putText(frame, f'#{track_id}', (x1, y1 - 10),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    cv.line(frame, (line_x1, line_y), (line_x2, line_y), (0, 255, 0), 2)
    cv.putText(frame, f'Vehicles: {car_count}', (20, 40),
               cv.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    out.write(frame)
    cv.imshow('Cars Counter', frame)

    if cv.waitKey(1) & 0xFF == ord('d'):
        break

cap.release()
out.release()
cv.destroyAllWindows()
print(f'✅ Done! Total vehicles counted: {car_count}')