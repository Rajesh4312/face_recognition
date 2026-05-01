import cv2
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import face_recognition
import os
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import time

from face import markAttendance, last_seen_time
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

# -------------------------------
# ENCODING
# -------------------------------
def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encodes = face_recognition.face_encodings(img)
        if encodes:
            encodeList.append(encodes[0])
    return encodeList

encodeListKnown = findEncodings(images)

# -------------------------------
# GUI SETUP
# -------------------------------
root = tk.Tk()
root.title("AI Attendance Dashboard")
root.geometry("900x700")

video_label = tk.Label(root)
video_label.pack()

status_label = tk.Label(root, text="Status: Detecting...", font=("Arial", 14))
status_label.pack(pady=5)

# -------------------------------
# TABLE
# -------------------------------
columns = ("Name", "Entry", "Exit", "Hours")
table = ttk.Treeview(root, columns=columns, show="headings")

for col in columns:
    table.heading(col, text=col)
    table.column(col, width=150)

table.pack(pady=10)

# -------------------------------
# DB TABLE UPDATE
# -------------------------------
def update_table():
    for row in table.get_children():
        table.delete(row)

    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("SELECT name, entry_time, exit_time FROM attendance")
    rows = cursor.fetchall()

    for row in rows:
        name, entry, exit = row

        hours = "-"
        if entry and exit:
            t1 = datetime.strptime(str(entry), "%H:%M:%S")
            t2 = datetime.strptime(str(exit), "%H:%M:%S")
            hours = str(t2 - t1)

        table.insert("", "end", values=(name, entry, exit, hours))

    conn.close()

# -------------------------------
# PIE CHART (DB VERSION)
# -------------------------------
def show_pie_chart():
    late = 0
    on_time = 0

    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute("SELECT status FROM attendance")
    rows = cursor.fetchall()

    for row in rows:
        if row[0] == "Late":
            late += 1
        else:
            on_time += 1

    conn.close()

    plt.figure()
    plt.pie([late, on_time], labels=["Late", "On Time"], autopct='%1.1f%%')
    plt.title("Late vs On Time")
    plt.show()

# -------------------------------
# BUTTON
# -------------------------------
tk.Button(root, text="Show Pie Chart 📊", command=show_pie_chart).pack(pady=5)

# -------------------------------
# CAMERA
# -------------------------------
cap = cv2.VideoCapture(0)
last_update = 0

def update_frame():
    global last_update

    ret, frame = cap.read()

    if ret:
        imgSmall = cv2.resize(frame, (0, 0), None, 0.25, 0.25)
        imgSmall = cv2.cvtColor(imgSmall, cv2.COLOR_BGR2RGB)

        faces = face_recognition.face_locations(imgSmall)
        encodes = face_recognition.face_encodings(imgSmall, faces)

        name_display = "UNKNOWN"

        for encodeFace, faceLoc in zip(encodes, faces):

            faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
            matchIndex = np.argmin(faceDis)

            if faceDis[matchIndex] < 0.5:
                name_display = classNames[matchIndex].upper()
                markAttendance(name_display)

        # COUNTDOWN
        if name_display != "UNKNOWN" and name_display in last_seen_time:
            elapsed = (datetime.now() - last_seen_time[name_display]).total_seconds()

            if elapsed < 120:
                remaining = int(120 - elapsed)
                mins = remaining // 60
                secs = remaining % 60
                status_label.config(text=f"{name_display} → Wait {mins}:{secs:02d} ⏳")
            else:
                status_label.config(text=f"{name_display} → Exit Allowed ✅")
        else:
            status_label.config(text=f"Status: {name_display}")

        # update table
        if time.time() - last_update > 2:
            update_table()
            last_update = time.time()

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame)
        imgtk = ImageTk.PhotoImage(image=img)

        video_label.imgtk = imgtk
        video_label.configure(image=imgtk)

    video_label.after(10, update_frame)

# -------------------------------
# RUN
# -------------------------------
update_frame()
root.mainloop()

cap.release()
cv2.destroyAllWindows()