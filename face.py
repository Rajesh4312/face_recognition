import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime,timedelta
from db import connect_db

# -------------------------------
# LOAD IMAGES
# -------------------------------
path = 'images'
images = []
classNames = []

for cl in os.listdir(path):
    img = cv2.imread(f'{path}/{cl}')
    if img is not None:
        images.append(img)
        classNames.append(os.path.splitext(cl)[0])

print(classNames)

# -------------------------------
# ENCODING
# -------------------------------
def findEncodings(images):
    encodeList = []

    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encodes = face_recognition.face_encodings(img)

        if len(encodes) != 0:
            encodeList.append(encodes[0])

    return encodeList

encodeListKnown = findEncodings(images)
print("Encoding Complete")

# -------------------------------
# GLOBAL MEMORY
# -------------------------------
last_seen_time = {}

# -------------------------------
# ATTENDANCE FUNCTION (MYSQL)
def markAttendance(name):
    conn = connect_db()
    cursor = conn.cursor()

    now = datetime.now()
    timeString = now.strftime('%H:%M:%S')
    dateString = now.strftime('%Y-%m-%d')

    # Late logic
    if now.hour > 9 or (now.hour == 9 and now.minute > 30):
        status = "Late"
    else:
        status = "On Time"

    cursor.execute(
        "SELECT entry_time, exit_time FROM attendance WHERE name=%s AND date=%s",
        (name, dateString)
    )
    record = cursor.fetchone()

    # 🟢 NEW ENTRY
    if record is None:
        cursor.execute(
            "INSERT INTO attendance (name, entry_time, exit_time, date, status) VALUES (%s,%s,%s,%s,%s)",
            (name, timeString, None, dateString, status)
        )

    else:
        entry_time, exit_time = record

        # 🔥 FIX: convert timedelta → time
        if isinstance(entry_time, timedelta):
            entry_time = (datetime.min + entry_time).time()

        # 🔥 create datetime object
        entry_datetime = datetime.combine(now.date(), entry_time)

        # 🔥 calculate time difference
        diff = (now - entry_datetime).total_seconds()

        # 🔥 AFTER 2 MIN → UPDATE EXIT
        if diff >= 120:
            if exit_time is None:
                cursor.execute(
                    "UPDATE attendance SET exit_time=%s WHERE name=%s AND date=%s",
                    (timeString, name, dateString)
                )

    conn.commit()
    conn.close()

# -------------------------------
# WEBCAM
# -------------------------------
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()

    if not success:
        break

    imgSmall = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    imgSmall = cv2.cvtColor(imgSmall, cv2.COLOR_BGR2RGB)

    facesCurFrame = face_recognition.face_locations(imgSmall)
    encodesCurFrame = face_recognition.face_encodings(imgSmall, facesCurFrame)

    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):

        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
        matchIndex = np.argmin(faceDis)

        if faceDis[matchIndex] < 0.5:

            name = classNames[matchIndex].upper()

            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1*4, x2*4, y2*4, x1*4

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, name, (x1, y2-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            markAttendance(name)

        else:
            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1*4, x2*4, y2*4, x1*4

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(img, "UNKNOWN", (x1, y2-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow('Webcam', img)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()