# detect_sign.py
import cv2
from ultralytics import YOLO
import numpy as np
import time

# Load model
model = YOLO('model/fingoV1-best.pt')  # Sesuai dengan path file tree kamu

# Class names (29 classes: A-Z + Delete, Enter, Space)
class_names = [
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
    'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
    'U', 'V', 'W', 'X', 'Y', 'Z',
    'Delete', 'Enter', 'Space'
]

# Buka kamera (0 = default camera)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Gagal membuka kamera")
    exit()

# Ukuran window (turunin dikit biar lebih ringan)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)   # Turunin dari 1280 ke 640
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)  # Turunin dari 720 ke 480

# Variable buat FPS
fps_start_time = time.time()
fps_frame_count = 0
fps_display = 0

print("Tekan 'q' untuk keluar")
print("Tekan 's' untuk screenshot")
print("Tekan 'r' untuk reset/resume")

while True:
    # Baca frame
    ret, frame = cap.read()
    if not ret:
        print("Error: Gagal membaca frame")
        break

    # Flip frame biar kayak mirror (optional)
    frame = cv2.flip(frame, 1)

    # Hitung FPS sebelum deteksi (biar tau bottleneck)
    fps_frame_count += 1
    if time.time() - fps_start_time >= 1.0:  # Update setiap 1 detik
        fps_display = fps_frame_count
        fps_frame_count = 0
        fps_start_time = time.time()
        print(f"FPS: {fps_display}")  # Print di terminal juga

    # Jalankan deteksi
    results = model(frame, conf=0.5, imgsz=320)  # imgsz=320 buat speed up

    # Render hasil deteksi
    annotated_frame = results[0].plot()

    # Tampilkan jumlah deteksi
    detections = results[0].boxes
    num_detections = len(detections)
    cv2.putText(annotated_frame, f'Detections: {num_detections}', 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Tampilkan FPS di frame
    cv2.putText(annotated_frame, f'FPS: {fps_display}', 
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Tampilkan ukuran frame (opsional)
    cv2.putText(annotated_frame, f'Size: {frame.shape[1]}x{frame.shape[0]}', 
                (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    # Tampilkan frame
    cv2.imshow('Sign Language Detection', annotated_frame)

    # Handle keyboard
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        # Screenshot
        timestamp = cv2.getTickCount()
        cv2.imwrite(f'screenshot_{timestamp}.jpg', annotated_frame)
        print(f"Screenshot saved: screenshot_{timestamp}.jpg")

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("Program selesai")
print(f"Average FPS terakhir: {fps_display}")