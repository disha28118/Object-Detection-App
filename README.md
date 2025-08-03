# YOLOv8 Real-Time Object Detection Web App

This project is a **real-time object detection web application** built using **YOLOv8**, **Streamlit**, and **OpenCV**. It can detect objects from **uploaded images**, **videos**, and even your **live webcam feed**. The app also allows switching between different YOLOv8 model types to understand the trade-off between speed and accuracy in real-time.

---

##  Features

-  Upload **images** and detect objects with bounding boxes and labels.
-  Upload **videos** and see frame-by-frame detection.
-  Use your **live webcam feed** for real-time object detection.
-  Switch between **YOLOv8n**, **YOLOv8s**, **YOLOv8m**, **YOLOv8l**, **YOLOv8x** models.
-  Upload your **custom-trained YOLOv8 model** (`.pt`) and test it.
-  Control **confidence threshold** for detection.
-  Display **FPS (Frames Per Second)** on webcam/video input.
- **Download** the output-detected images or videos

---

##  Tech Stack

 Python              
 Streamlit           
 OpenCV              
 PyTorch, YOLOv8     
 Ultralytics         
     
---

# Install required packages:

pip install -r requirements.txt

# Run the Streamlit app:

streamlit run app.py

# Understanding YOLOv8 Models
Model	Speed (FPS)	Accuracy	Size (MB)	Use Case
yolov8n	Very Fast	Low	~5 MB	Real-time, low power
yolov8s	Fast	Medium	~11 MB	Balanced tasks
yolov8m	Moderate	High	~25 MB	Accuracy-focused tasks
yolov8l	Slow	Very High	~45 MB	Accuracy prioritized
yolov8x	Slowest	Highest	~70 MB	Max accuracy

# Example Outputs
Image Input	Video Input	Webcam Stream
 Detected Objects with Bounding Boxes	
Frame-by-frame detection	
 Real-time object updates