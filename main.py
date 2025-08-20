import cv2
import dlib
import numpy as np
from scipy.spatial import distance
import urllib.request
import os
import hashlib
import winsound
from tqdm import tqdm
import csv
from datetime import datetime
import time

# =============================================
# 1. PROGRESS BAR CLASS FOR MODEL DOWNLOAD
# =============================================
class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)

def download_with_progress(url, filename):
    try:
        with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=url.split('/')[-1]) as t:
            urllib.request.urlretrieve(url, filename, reporthook=t.update_to)
        return True
    except Exception as e:
        print(f"\nDownload failed: {e}")
        return False

def verify_model():
    MIRROR_URLS = [
        "https://github.com/italojs/facial-landmarks-recognition/raw/master/shape_predictor_68_face_landmarks.dat",
        "https://drive.usercontent.google.com/download?id=1W5vZy2etitAblLd1Nsqk2T5O4z7E4D2l&export=download&confirm=t"
    ]
    MODEL_FILE = "shape_predictor_68_face_landmarks.dat"
    # If you used another .dat, update EXPECTED_HASH and EXPECTED_SIZE accordingly.
    EXPECTED_HASH = "8f4e7b8e53d3a5a4f37a8b6c0e4d5b2d"
    EXPECTED_SIZE = 99693937

    if os.path.exists(MODEL_FILE):
        try:
            with open(MODEL_FILE, "rb") as f:
                file_hash = hashlib.md5(f.read()).hexdigest()
            if file_hash == EXPECTED_HASH and os.path.getsize(MODEL_FILE) == EXPECTED_SIZE:
                print("✅ Valid model file found")
                return True
            print("⚠️ Existing file is corrupted, redownloading...")
            os.remove(MODEL_FILE)
        except Exception as e:
            print(f"⚠️ Error checking existing file: {e}")

    print("🌐 Downloading facial landmark model (95.1 MB)...")
    for i, url in enumerate(MIRROR_URLS, 1):
        print(f"\nAttempting Mirror {i}/{len(MIRROR_URLS)}...")
        if download_with_progress(url, MODEL_FILE):
            if os.path.getsize(MODEL_FILE) == EXPECTED_SIZE:
                print("✅ Download complete!")
                return True
            os.remove(MODEL_FILE)

    print("❌ All download attempts failed")
    return False

# Verify / download model
if not verify_model():
    print("Please check your internet connection and try again")
    exit()

# Load dlib detectors
try:
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
    print("🚀 Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit()

# =============================================
# 2. EAR & MAR FUNCTIONS
# =============================================
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    if C == 0:
        return 0.0
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(mouth):
    A = distance.euclidean(mouth[0], mouth[6])
    B = distance.euclidean(mouth[2], mouth[10])
    C = distance.euclidean(mouth[4], mouth[8])
    if A == 0:
        return 0.0
    return (B + C) / (2.0 * A)

# =============================================
# 3. CSV LOGGING HELPERS
# =============================================
CSV_FILENAME = "drowsiness_log.csv"
def ensure_csv_exists():
    if not os.path.exists(CSV_FILENAME):
        with open(CSV_FILENAME, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Timestamp", "Event Type", "Video Filename", "EAR", "MAR"])

def log_event(timestamp, event_type, video_filename, ear, mar):
    with open(CSV_FILENAME, mode='a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([timestamp, event_type, video_filename, f"{ear:.3f}", f"{mar:.3f}"])

# =============================================
# 4. MAIN LOOP WITH RECORDING
# =============================================
def main():
    ensure_csv_exists()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Error: Could not open webcam")
        exit()

    # Read first frame to get frame size for VideoWriter
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Couldn't read from webcam")
        cap.release()
        exit()

    frame_height, frame_width = frame.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # mp4 container

    # Thresholds & parameters (adjust after calibration)
    EAR_THRESHOLD = 0.30        # try 0.28-0.32 based on your calibration
    MAR_THRESHOLD = 0.50        # adjust if too sensitive
    DROWSY_FRAMES_THRESHOLD = 5 # number of consecutive frames below EAR to consider drowsy
    RECORD_SECONDS = 5          # how many seconds to record after an event

    # runtime state
    drowsy_frames = 0
    ALARM_ON = False
    drowsy_count = 0
    yawn_count = 0

    # recording state
    recording_writer = None
    recording_end_time = 0
    recording_filename = None

    print("\nStarting drowsiness detection...")
    print("Press 'q' to quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Frame read error")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray)

        # default EAR/MAR shown if no face
        display_ear = 0.0
        display_mar = 0.0

        for face in faces:
            landmarks = predictor(gray, face)
            left_eye = [(landmarks.part(n).x, landmarks.part(n).y) for n in range(36, 42)]
            right_eye = [(landmarks.part(n).x, landmarks.part(n).y) for n in range(42, 48)]
            avg_ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0
            display_ear = avg_ear

            mouth = [(landmarks.part(n).x, landmarks.part(n).y) for n in range(48, 68)]
            mar = mouth_aspect_ratio(mouth)
            display_mar = mar

            # Show EAR & MAR on screen (top-right)
            cv2.putText(frame, f"EAR: {avg_ear:.2f}", (frame_width - 180, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"MAR: {mar:.2f}", (frame_width - 180, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Show event counts
            cv2.putText(frame, f"Drowsy Count: {drowsy_count}", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(frame, f"Yawn Count: {yawn_count}", (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            # Drowsiness detection (eye closure)
            if avg_ear < EAR_THRESHOLD:
                drowsy_frames += 1
                if drowsy_frames >= DROWSY_FRAMES_THRESHOLD and not ALARM_ON:
                    # Trigger drowsiness event
                    ALARM_ON = True
                    drowsy_count += 1
                    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                    recording_filename = f"event_DrowsinessAlert_{timestamp}.mp4"
                    recording_end_time = time.time() + RECORD_SECONDS
                    recording_writer = cv2.VideoWriter(recording_filename, fourcc, 20.0, (frame_width, frame_height))
                    winsound.Beep(1000, 1000)  # 1 second beep
                    cv2.putText(frame, "DROWSINESS ALERT!", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    # Log immediately (video will be saved as file when recording finishes)
                    log_event(datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "Drowsiness Alert", recording_filename, avg_ear, mar)
            else:
                drowsy_frames = 0
                ALARM_ON = False

            # Yawn detection
            if mar > MAR_THRESHOLD:
                yawn_count += 1
                timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                recording_filename = f"event_Yawn_{timestamp}.mp4"
                recording_end_time = time.time() + RECORD_SECONDS
                recording_writer = cv2.VideoWriter(recording_filename, fourcc, 20.0, (frame_width, frame_height))
                cv2.putText(frame, "YAWN DETECTED!", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                # Log immediately
                log_event(datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "Yawn Detected", recording_filename, avg_ear, mar)

            # Draw facial landmarks (eyes + mouth)
            for (x, y) in left_eye + right_eye + mouth:
                cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

            # (Break after first face so we only process the main detected face)
            break

        # If currently recording, write the current frame
        if recording_writer is not None:
            # write frame to the recording
            recording_writer.write(frame)

            # if recording time finished -> release writer and clear
            if time.time() >= recording_end_time:
                recording_writer.release()
                print(f"📹 Saved event video: {recording_filename}")
                recording_writer = None
                recording_filename = None

        # If no face detected, still show counts and placeholders
        if len(faces) == 0:
            cv2.putText(frame, "No face detected", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(frame, f"EAR: {display_ear:.2f}", (frame_width - 180, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"MAR: {display_mar:.2f}", (frame_width - 180, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("Drowsiness Detector", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    if recording_writer is not None:
        recording_writer.release()
    cap.release()
    cv2.destroyAllWindows()
    print("\nDetection stopped")

if __name__ == "__main__":
    main()
