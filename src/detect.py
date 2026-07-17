import cv2
import os
import math
from ultralytics import YOLO

# -------------------------------
# LOAD MODEL
# -------------------------------
model = YOLO("yolov8m.pt")

print("Select Mode:")
print("1 - Webcam")
print("2 - Folder (Images/Videos)")
choice = input("Enter choice: ")

# =====================================================
# COMMON VARIABLES
# =====================================================
# =====================================================
# COMMON VARIABLES
# =====================================================
group_history = []

# Stores previous position of each tracked dog
track_history = {}

# Stores previous movement direction
direction_history = {}

# =====================================================
# FUNCTION: PACK DETECTION
# =====================================================
def detect_groups(dog_positions):
    groups = []
    used = set()
    DIST = 120

    for i in range(len(dog_positions)):
        if i in used:
            continue

        group = [dog_positions[i]]
        used.add(i)

        for j in range(len(dog_positions)):
            if j != i and j not in used:

                x1, y1 = dog_positions[i][1], dog_positions[i][2]
                x2, y2 = dog_positions[j][1], dog_positions[j][2]

                if math.hypot(x1-x2, y1-y2) < DIST:
                    group.append(dog_positions[j])
                    used.add(j)

        if len(group) >= 2:
            groups.append(group)

    return groups

# =====================================================
# FUNCTION: DRAW PACKS
# =====================================================
def draw_groups(frame, groups):
    for group in groups:
        xs = [p[1] for p in group]
        ys = [p[2] for p in group]

        cx = sum(xs)//len(xs)
        cy = sum(ys)//len(ys)

        radius = 40 + len(group)*15

        cv2.circle(frame, (cx,cy), radius, (0,255,255), 3)
        cv2.putText(frame, f"Pack({len(group)})",
                    (cx-40,cy-40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0,255,255),2)

# =====================================================
# 🎥 WEBCAM MODE
# =====================================================
if choice == "1":

    cap = cv2.VideoCapture(0)
    track_history = {}

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        results = model.track(
            frame,
            persist=True,
            classes=[0,16],    # Dog class only
            conf=0.10,
            tracker="bytetrack.yaml"
        )

        dog_positions = []
        dog_count = 0

        for r in results:

            print("Total Detections:", len(r.boxes))

            if r.boxes.id is not None:

                print("Tracked IDs:", r.boxes.id)

                boxes = r.boxes.xyxy
                ids = r.boxes.id.int().tolist()

                for box, tid in zip(boxes, ids):

                    dog_count += 1

                    x1, y1, x2, y2 = map(int, box)

                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2
                    # -------------------------
                    # SPEED CALCULATION
                    # -------------------------
                    speed = 0

                    if tid in track_history:

                        old_x, old_y = track_history[tid]

                        speed = math.hypot(cx - old_x, cy - old_y)

                    track_history[tid] = (cx, cy)
                    if speed < 5:
                        behaviour = "Normal"
                    elif speed < 15:
                        behaviour = "Active"        
                    else:
                        behaviour = "Abnormal"

                    dog_positions.append((tid, cx, cy))

        
                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"ID {tid}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )
                    cv2.putText(
                        frame,
                        f"Speed: {speed:.1f}",
                        (x1, max(20, y1 - 30)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0,255,255),
                        2
                        )
                    cv2.putText(
                        frame,
                        f"Status: {behaviour}",
                        (x1, y2 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 255),
                        2
                        )

        groups = detect_groups(dog_positions)

        group_history.append(len(groups))

        if len(group_history) > 10:
            group_history.pop(0)

        stable_groups = int(sum(group_history) / len(group_history))

        # Dog Count
        cv2.putText(
            frame,
            f"Dogs: {dog_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 0, 0),
            2
        )

        # Pack Count
        cv2.putText(
            frame,
            f"Packs: {stable_groups}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

        draw_groups(frame, groups)

        cv2.imshow("Webcam", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# =====================================================
# 📂 FOLDER MODE
# =====================================================
elif choice == "2":

    folder = "data/videos"

    files = [f for f in os.listdir(folder)
             if f.lower().endswith(('.mp4','.avi','.jpg','.png','.jpeg'))]

    files.sort()
    idx = 0

    if not files:
        print("No supported files found in", folder)

    while idx < len(files):

        path = os.path.join(folder, files[idx])
        print("Now Playing:", files[idx])

        if path.lower().endswith(('.jpg', '.png', '.jpeg')):

            frame = cv2.imread(path)
            if frame is None:
                print("Failed to load image:", path)
                idx += 1
                continue

            results = model(
                frame,
                classes=[0, 16]
                )
            dog_positions = []
            human_positions = []
            dog_box_info = [] 
            dog_id = 1
            human_id = 1

            for r in results:
                for box in r.boxes:
                    cls = int(box.cls[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2
                        # -------------------
                        # DOG
                        # -------------------
                    if cls == 16:

                        dog_positions.append((dog_id, cx, cy))
                        dog_box_info.append(
                            (dog_id,
                             x1,
                             y1,
                             x2,
                             y2
                             )
                            )
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(
                            frame,
                            f"ID {dog_id}",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2
                        )
                        dog_id += 1
                    # -------------------
                    # HUMAN
                    # -------------------
                    elif cls == 0:

                            human_positions.append((human_id,cx,cy))

                            cv2.rectangle(frame,(x1,y1),(x2,y2),(255,0,0),2)

                            cv2.putText(
                                frame,
                                f"Human {human_id}",
                                (x1,y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (255,0,0),
                                2
                            )

                            human_id += 1    

            groups = detect_groups(dog_positions)
            dog_count = len(dog_positions)
            human_count = len(human_positions)
            # ----------------------------------------
            # DOG-HUMAN DISTANCE
            # ----------------------------------------

            for dog in dog_positions:

                dog_id, dog_x, dog_y = dog

                nearest_distance = float("inf")

                for human in human_positions:

                    human_id, human_x, human_y = human

                    distance = math.hypot(
                        dog_x - human_x,
                        dog_y - human_y
                )

                    if distance < nearest_distance:
                        nearest_distance = distance
                        # ----------------------------------------
                        # BEHAVIOUR BASED ON DISTANCE
                        # ----------------------------------------

                    if nearest_distance > 200:
                        behaviour = "Safe"

                    elif nearest_distance > 100:
                        behaviour = "Approaching"

                    else:
                        behaviour = "Close"
                         # <<< ADD YOUR CODE HERE >>>
                        for info in dog_box_info:
                            if info[0] == dog_id:
                                x1, y1, x2, y2 = info[1], info[2], info[3], info[4]
                                cv2.putText(
                                    frame,
                                    f"Distance: {nearest_distance:.1f}",
                                    (x1, max(20, y1 - 30)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5,
                                    (255, 255, 0),
                                    2
                                )
                                cv2.putText(
                                    frame,
                                    f"Status: {behaviour}",
                                    (x1, y2 + 20),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5,
                                    (0, 0, 255),
                                    2
                                )
                      

            cv2.putText(
                frame,
                f"Dogs: {dog_count}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 0),
                2
            )

            cv2.putText(
                frame,
                f"Packs: {len(groups)}",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )
            cv2.putText(
                frame,
                f"Humans: {human_count}",
                (20,80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,255),
                2
            )
            

            draw_groups(frame, groups)
            cv2.imshow("Image", frame)

            key = cv2.waitKey(0)
            if key == ord('n'):
                idx += 1
                cv2.destroyWindow("Image")
            elif key == ord('q'):
                break
            else:
                idx += 1
                cv2.destroyWindow("Image")

        else:

            cap = cv2.VideoCapture(path)
            track_history = {}
            if not cap.isOpened():
                print("Failed to open video:", path)
                idx += 1
                continue

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                results = model.track(
                    frame,
                    persist=True,
                    classes=[0,16],
                    conf=0.10,
                    tracker="bytetrack.yaml"
                )

                dog_positions = []
                dog_count = 0

                for r in results:
                    if r.boxes.id is not None:
                        boxes = r.boxes.xyxy
                        ids = r.boxes.id.int().tolist()
                        for box, tid in zip(boxes, ids):
                            dog_count += 1
                            x1, y1, x2, y2 = map(int, box)
                            cx = (x1 + x2) // 2
                            cy = (y1 + y2) // 2
                            if tid in track_history:
                                print("Dog already seen")
                            else:
                                print("New Dog")
                            # -------------------------
                            # SPEED CALCULATION
                            # -------------------------
                            speed = 0

                            if tid in track_history:

                                old_x, old_y = track_history[tid]

                                speed = math.hypot(cx - old_x, cy - old_y)

                            track_history[tid] = (cx, cy)
                            print(track_history)
                            if speed < 5:
                                 behaviour = "Normal"
                                 
                            elif speed < 15:
                                behaviour = "Active"
                            else:
                                 behaviour = "Abnormal"
                            
                            dog_positions.append((tid, cx, cy))
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            cv2.putText(
                                frame,
                                f"ID {tid}",
                                (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (0, 255, 0),
                                2
                            )
                            cv2.putText(
                                frame,
                                f"Speed: {speed:.1f}",
                                (x1,max(20, y1 - 30)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (255, 255, 0),
                                2
                                )
                            cv2.putText(
                                frame,
                                f"Status: {behaviour}",
                                (x1, y2 + 20),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (0, 0, 255),
                                2
                            )
                                

                groups = detect_groups(dog_positions)
                group_history.append(len(groups))
                if len(group_history) > 10:
                    group_history.pop(0)
                stable_groups = int(sum(group_history) / len(group_history))

                cv2.putText(
                    frame,
                    f"Dogs: {dog_count}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 0, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Packs: {stable_groups}",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

                draw_groups(frame, groups)
                cv2.imshow("Video", frame)

                key = cv2.waitKey(30)
                if key == ord('n'):
                    break
                elif key == ord('q'):
                    cap.release()
                    cv2.destroyAllWindows()
                    exit()

            cap.release()
            idx += 1

    cv2.destroyAllWindows()

else:
    print("Invalid choice")