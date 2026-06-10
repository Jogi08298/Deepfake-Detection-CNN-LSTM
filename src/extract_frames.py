import cv2
import os

def extract_frames(video_path, output_folder, frame_count=20):
    cap = cv2.VideoCapture(video_path)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(total_frames // frame_count, 1)

    count = 0
    saved = 0

    while cap.isOpened():
        ret, frame = cap.read()

        if not ret:
            break

        if count % step == 0 and saved < frame_count:
            frame = cv2.resize(frame, (64, 64))
            filename = os.path.join(output_folder, f"frame_{saved}.jpg")
            cv2.imwrite(filename, frame)
            saved += 1

        count += 1

    cap.release()

# Example
extract_frames("../dataset/fake/fake1.mp4", "../dataset/fake/video1")