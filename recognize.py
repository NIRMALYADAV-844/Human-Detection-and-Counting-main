import cv2
import csv

# Load trained face model
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer/face_model.yml")

# Load registered names
names = {}

with open("trainer/names.csv", "r") as file:
    reader = csv.reader(file)
    next(reader)  # Skip header row

    for row in reader:
        names[int(row[0])] = row[1]

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Start webcam
camera = cv2.VideoCapture(0)

while True:
    ret, frame = camera.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.2, minNeighbors=5
    )

    count = 0

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        label, confidence = recognizer.predict(face)
        print("Name:", names.get(label), "Confidence:", confidence)

        if confidence < 90:
            name = names.get(label, "Unknown")
        else:
            name = "Unknown"

        count += 1

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, name, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.putText(frame, "Face Count: " + str(count), (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Face Recognition and Counting", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()