import os
import cv2
import numpy as np

IMG_SIZE = 64
SEQUENCE_LENGTH = 20

def load_data(data_dir):
    X = []
    y = []

    categories = ["real", "fake"]

    for label, category in enumerate(categories):
        path = os.path.join(data_dir, category)

        for video_folder in os.listdir(path):
            frames = []

            folder_path = os.path.join(path, video_folder)

            frame_files = sorted(os.listdir(folder_path))

            for frame_name in frame_files[:SEQUENCE_LENGTH]:
                frame_path = os.path.join(folder_path, frame_name)

                image = cv2.imread(frame_path)
                image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
                image = image / 255.0

                frames.append(image)

            if len(frames) == SEQUENCE_LENGTH:
                X.append(frames)
                y.append(label)

    return np.array(X), np.array(y)