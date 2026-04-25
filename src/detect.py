import cv2
import os
from ultralytics import YOLO

# -------------------------------
# LOAD MODEL (SAME FOR ALL)
# -------------------------------
model = YOLO("yolov8m.pt")

CONF_THRESHOLD = 0.25

# -------------------------------
# SELECT MODE
# -------------------------------
print("Select Mode:")
print("1 - Webcam")
print("2 - Folder (Images/Videos)")

choice = input("Enter choice: ")

# =====================================================
# 🎥 WEBCAM MODE (SMOOTH + ACCURATE)
# =====================================================
if choice == "1":

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("❌ Camera not opening")
        exit()

    frame_count = 0
    last_boxes = []
    last_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))

        frame_count += 1

        # 🔥 Run detection every 3 frames
        if frame_count % 3 == 0:
            results = model(frame, conf=CONF_THRESHOLD, imgsz=640)

            last_boxes = []
            last_count = 0

            for r in results:
                for box in r.boxes:
                    if int(box.cls[0]) == 16:
                        last_count += 1
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        last_boxes.append((x1, y1, x2, y2))

        # Draw last detected boxes (smooth display)
        for (x1, y1, x2, y2) in last_boxes:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        cv2.putText(frame, f"Dogs: {last_count}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow("Webcam Dog Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# =====================================================
# 📂 FOLDER MODE (ACCURATE)
# =====================================================
elif choice == "2":

    folder_path = "data/videos"

    files = [f for f in os.listdir(folder_path)
             if f.lower().endswith(('.mp4', '.avi', '.jpg', '.png', '.jpeg'))]

    files.sort()
    index = 0

    while index < len(files):

        file_path = os.path.join(folder_path, files[index])
        print(f"Now Playing: {files[index]}")

        # ---------------- IMAGE ----------------
        if file_path.lower().endswith(('.jpg', '.png', '.jpeg')):

            frame = cv2.imread(file_path)

            results = model(frame, conf=CONF_THRESHOLD, iou=0.5, imgsz=960)

            dog_count = 0

            for r in results:
                for box in r.boxes:
                    if int(box.cls[0]) == 16:
                        dog_count += 1
                        x1, y1, x2, y2 = map(int, box.xyxy[0])

                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            cv2.putText(frame, f"Dogs: {dog_count}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            cv2.imshow("Detection", frame)

            key = cv2.waitKey(0) & 0xFF

            if key == ord('n'):
                index += 1
            elif key == ord('q'):
                break

        # ---------------- VIDEO ----------------
        else:
            cap = cv2.VideoCapture(file_path)

            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps == 0:
                fps = 25

            delay = int(1000 / fps)

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                results = model(frame, conf=CONF_THRESHOLD, iou=0.5, imgsz=960)

                dog_count = 0

                for r in results:
                    for box in r.boxes:
                        if int(box.cls[0]) == 16:
                            dog_count += 1
                            x1, y1, x2, y2 = map(int, box.xyxy[0])

                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                cv2.putText(frame, f"Dogs: {dog_count}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                cv2.imshow("Detection", frame)

                key = cv2.waitKey(delay) & 0xFF

                if key == ord('n'):
                    break
                elif key == ord('q'):
                    cap.release()
                    cv2.destroyAllWindows()
                    exit()

            cap.release()
            index += 1

    cv2.destroyAllWindows()

else:
    print("Invalid choice")