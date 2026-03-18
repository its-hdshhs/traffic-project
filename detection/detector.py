import cv2
from ultralytics import YOLO
from config import MODEL_PATH, CAMERA_SOURCE, CONFIDENCE_THRESHOLD

model = YOLO(MODEL_PATH)


live_data = {
    "car": 0,
    "bike": 0,
    "bus": 0,
    "truck": 0,
    "total": 0
}

counted_ids = set()

def generate_frames():
    global live_data, counted_ids

    cap = cv2.VideoCapture(CAMERA_SOURCE)

    cap.set(3, 640)
    cap.set(4, 480)

    while True:
        success, frame = cap.read()
        if not success:
            break


        results = model.track(frame, persist=True)

        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue

            for box in boxes:
                conf = float(box.conf[0])
                if conf < CONFIDENCE_THRESHOLD:
                    continue

                cls = int(box.cls[0])
                track_id = int(box.id[0]) if box.id is not None else None

                # 🔥 count only new unique vehicles
                if track_id is not None and track_id not in counted_ids:
                    counted_ids.add(track_id)

                    if cls == 2:
                        live_data["car"] += 1
                    elif cls == 3:
                        live_data["bike"] += 1
                    elif cls == 5:
                        live_data["bus"] += 1
                    elif cls == 7:
                        live_data["truck"] += 1

                    live_data["total"] += 1

       
        annotated = results[0].plot()

        y = 30
        for key, value in live_data.items():
            cv2.putText(
                annotated,
                f"{key}: {value}",
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
            y += 30

        
        _, buffer = cv2.imencode('.jpg', annotated)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')