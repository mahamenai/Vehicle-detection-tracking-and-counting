import cv2 as cv

cap=cv.VideoCapture('cars.mp4')

object_detector=cv.createBackgroundSubtractorMOG2(history=100,varThreshold=8)

def rescaleFrame(frame,scale=0.4):
    width=int(frame.shape[1] * scale)
    height=int(frame.shape[0] * scale)
    dimensions=(width,height)
    return cv.resize(frame,dimensions,interpolation=cv.INTER_AREA)
out = cv.VideoWriter('output.avi', cv.VideoWriter_fourcc(*'XVID'), 30, (int(cap.get(3)*0.4), int(cap.get(4)*0.4)))

line_y=150
offset=10
car_count=0
car_id = 0
cars_dict = {}
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_resized = rescaleFrame(frame)

    roi=frame_resized[100:432, 120:650]

    mask=object_detector.apply(roi)
    _,mask=cv.threshold(mask,254,255,cv.THRESH_BINARY)
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (5,5))
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
    
    contours,_ =cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    current_centers = []
    for cnt in contours:
        area=cv.contourArea(cnt)
        if area>950:
            x,y,w,h=cv.boundingRect(cnt)
            if w > 50 and h > 50:
                cx = x + w // 2
                cy = y + h // 2
                current_centers.append((cx, cy))
                cv.rectangle(roi,(x,y),(x+w,y+h),(255,0,0),3)
    new_cars_dict = {}
    for (cx, cy) in current_centers:
        matched = False
        for id_key, (prev_cx, prev_cy, counted) in cars_dict.items():
            if abs(cx - prev_cx) < 25 and abs(cy - prev_cy) < 30:  # si c'est la même voiture
                new_cars_dict[id_key] = [cx, cy, counted]
                matched = True
                break
        if not matched:
            car_id += 1
            new_cars_dict[car_id] = [cx, cy, False]

    for id_key, (cx, cy, counted) in new_cars_dict.items():
        if not counted and line_y - offset < cy < line_y + offset:
            car_count += 1
            new_cars_dict[id_key][2] = True

    cars_dict = new_cars_dict
    cv.line(roi, (0, line_y), (roi.shape[1], line_y), (0, 255, 0), 2)
    cv.putText(frame_resized, f'Vehicles: {car_count}', (50, 50), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)       
    out.write(frame_resized)    
    cv.imshow('roi', roi)
    cv.imshow('cars2', frame_resized)
    cv.imshow('mask', mask)
    if cv.waitKey(20) & 0xFF==ord('d'):
        break

cap.release()
out.release()
cv.destroyAllWindows()