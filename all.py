import torch
import cv2
import time

# โหลดโมเดล YOLOv5 pre-trained
model = torch.hub.load('ultralytics/yolov5', 'yolov5s')

# เปิดกล้อง
cap = cv2.VideoCapture(0)

prev_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # วัดเวลาเริ่มต้น
    start_time = time.time(+)
    
    # ตรวจจับวัตถุ
    results = model(frame)
    
    # ดึงผลลัพธ์เป็น DataFrame
    df = results.pandas().xyxy[0]
    
    # กรองคน
    people = df[df['name'] == 'person']
    
    # วาดกล่อง
    for _, row in people.iterrows():
        x1, y1, x2, y2 = int(row['xmin']), int(row['ymin']), int(row['xmax']), int(row['ymax'])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
    
    count = len(people)
    
    # วัดเวลาเสร็จ
    end_time = time.time()
    fps = 1 / (end_time - prev_time) if prev_time else 0
    prev_time = end_time
    
    # แสดงจำนวนคนและ FPS
    cv2.putText(frame, f'People count: {count}', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
    cv2.putText(frame, f'FPS: {fps:.2f}', (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)
    
    cv2.imshow('YOLO People Counting with FPS', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()