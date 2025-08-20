# 🚗 Driver Drowsiness Detector  

A real-time driver drowsiness detection system built using **Python, OpenCV, and dlib**.  
The system continuously monitors a driver’s eye movements and calculates the **Eye Aspect Ratio (EAR)** to detect signs of fatigue. If drowsiness is detected, an **audio alarm** is triggered to alert the driver, thereby enhancing road safety.  

---

## ✨ Features
- 🔍 Real-time facial landmark detection  
- 👁️ Eye Aspect Ratio (EAR) based blink & drowsiness detection  
- 🔔 Automatic alarm sound when drowsiness is detected  
- 📷 Works with live webcam video stream  

---

## 🛠️ Tech Stack
- **Python**  
- **OpenCV** – for real-time computer vision processing  
- **dlib** – for facial landmark detection  

---

## 📂 Project Structure
Driver-Drowsiness-Detector/
│── main.py # Main script to run detection
│── requirements.txt # List of dependencies
│── README.md # Project documentation
│── assets/ # (Optional) images or flowchart for demo

📊 Output

✅ Detects abnormal blinking patterns and drowsiness

✅ Triggers alarm sound if drowsiness is detected

✅ Displays “DROWSINESS ALERT!” on the screen

🎯 Use Case

This project can be integrated into driver assistance systems to reduce accidents caused by fatigue and improve road safety.

📸 Demo
![output](image.png)

📜 License

This project is licensed under the MIT License.

Flowchart
![flowchart](<DRIVER DROWSINESS DETECTOR DIAGRAM.png>)

 Abstract

 The Driver Drowsiness Detector is a real-time system designed to monitor a driver's facial features
 using computer vision to detect signs of fatigue or drowsiness. This project leverages OpenCV, dlib,
 and machine learning algorithms to calculate Eye Aspect Ratio (EAR) and Mouth Aspect Ratio
 (MAR) for detecting prolonged eye closure and yawning events. Upon detecting drowsiness, the
 system triggers an audible alarm to alert the driver, thereby enhancing road safety.

 Problem Statement

 Drowsiness among drivers is a significant cause of road accidents globally. Traditional methods to
 detect driver fatigue rely on self-reporting or physical roadside checks, which are unreliable and
 inefficient. There is a need for an automated, real-time detection system that can monitor drivers
 continuously without causing distraction.

 Proposed Solution

 Our solution uses a webcam feed to continuously monitor the driver’s facial landmarks. By
 calculating the Eye Aspect Ratio (EAR) and Mouth Aspect Ratio (MAR) in real time, the system can
 detect when the driver’s eyes remain closed for an extended period or when frequent yawning
 occurs. Once detected, an alarm sound is triggered to alert the driver.

 Methodology

 1. Capture video frames from the webcam. 2. Detect the driver's face using dlib's frontal face
 detector. 3. Predict facial landmarks using a pre-trained shape predictor model. 4. Calculate EAR
 and MAR from the landmarks. 5. Compare EAR and MAR against defined thresholds. 6. Trigger
 alarm if thresholds indicate drowsiness or yawning.
 Tech Stack- Programming Language: Python - Libraries: OpenCV, dlib, NumPy, Matplotlib, SciPy - Tools:
 Webcam, shape_predictor_68_face_landmarks.dat

Conclusion

 The Driver Drowsiness Detector effectively identifies driver fatigue using computer vision
 techniques and real-time facial landmark monitoring. By integrating automated alerts, it serves as a
 proactive measure to prevent accidents caused by drowsiness. Future improvements may include
 integrating the system into mobile devices or vehicle infotainment systems for wider adoption