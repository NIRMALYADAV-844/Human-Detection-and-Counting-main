
import cv2
import csv
import numpy as np
from pathlib import Path

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Create LBPH recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
labels = []
names = {}

# Read CSV file
with open("people.csv", "r") as file:
    reader = csv.DictReader(file)

    for person in reader:
        person_id = int(person["id"])
        name = person["name"]

        names[person_id] = name

        folder = Path("dataset") / name

        if not folder.exists():
            print("Folder not found:", folder)
            continue

        for image_path in folder.iterdir():

            if image_path.suffix.lower() not in [
                ".jpg", ".jpeg", ".png"
            ]:
                continue

            image = cv2.imread(str(image_path))

            if image is None:
                continue

            gray = cv2.cvtColor(
                image, cv2.COLOR_BGR2GRAY
            )

            detected_faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )

            if len(detected_faces) == 0:
                print("No face found:", image_path)
                continue

            # Select largest face
            x, y, w, h = max(
                detected_faces,
                key=lambda f: f[2] * f[3]
            )

            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (200, 200))

            faces.append(face)
            labels.append(person_id)

            print("Processed:", name, image_path.name)

# Train and save model
if len(faces) > 0:

    recognizer.train(
        faces,
        np.array(labels, dtype=np.int32)
    )

    Path("trainer").mkdir(exist_ok=True)

    recognizer.save("trainer/face_model.yml")

    with open("trainer/names.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "name"])

        for person_id, name in names.items():
            writer.writerow([person_id, name])

    print("\nTraining completed!")
    print("Total face images:", len(faces))
    print("Registered people:", len(set(labels)))

else:
    print("No faces found. Check your dataset.")
