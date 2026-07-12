import cv2
import easyocr
from ultralytics import YOLO
import datetime
import csv

# Load YOLO model
model = YOLO("yolov8n.pt")

# EasyOCR reader
reader = easyocr.Reader(['en'])

# Webcam
cap = cv2.VideoCapture(0)

# Create CSV file
csv_file = open("detected_plates.csv", "a", newline="")
writer = csv.writer(csv_file)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Detect objects
    results = model(frame)

    for result in results:

        boxes = result.boxes

        for box in boxes:

            cls = int(box.cls[0])

            # COCO class 2 = Car
            if cls == 2:

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                car = frame[y1:y2, x1:x2]

                # OCR directly on vehicle image
                text = reader.readtext(car)

                plate = ""

                for t in text:
                    plate += t[1] + " "

                cv2.rectangle(frame, (x1, y1), (x2, y2),
                              (0,255,0),2)

                cv2.putText(frame,
                            plate,
                            (x1,y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0,255,0),
                            2)

                if plate != "":

                    time = datetime.datetime.now()

                    writer.writerow([plate,time])

    cv2.imshow("License Plate Recognition",frame)

    if cv2.waitKey(1)==27:
        break

cap.release()
csv_file.close()
cv2.destroyAllWindows()