
import streamlit as st
import cv2
import tempfile
import os
from utils.yolo_utils import load_model, detect_objects

st.set_page_config(page_title="YOLOv8 Object Detection", layout="wide")
st.title("🔍 Real-time Object Detection ")

# Sidebar controls
model_type = st.sidebar.selectbox("Select YOLOv8 Model", ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"])
uploaded_model = st.sidebar.file_uploader("Upload Custom YOLOv8 Model (.pt)", type=["pt"])
confidence = st.sidebar.slider("Confidence Threshold", min_value=0.1, max_value=1.0, value=0.25, step=0.05)
show_fps = st.sidebar.checkbox("Show FPS (for video/webcam)", value=True)
task_type = st.sidebar.radio("Choose Task", ["Image", "Video", "Webcam"])

# Load YOLOv8 model
if uploaded_model:
    temp_model_path = tempfile.NamedTemporaryFile(delete=False, suffix=".pt")
    temp_model_path.write(uploaded_model.read())
    model = load_model(temp_model_path.name)
else:
    model = load_model(model_type)

if task_type == "Image":
    img_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])
    if img_file:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(img_file.read())
        img_path = tfile.name
        output_path = img_path.replace(".", "_detected.")
        result_img = detect_objects(model, img_path, conf=confidence, save_path=output_path)
        st.image(result_img, caption="Detected Image", use_column_width=True)
        with open(output_path, "rb") as f:
            st.download_button("Download Detected Image", f, file_name="detected_image.jpg")

elif task_type == "Video":
    video_file = st.file_uploader("Upload Video", type=["mp4", "avi", "mov"])
    if video_file:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(video_file.read())
        video_path = tfile.name
        output_video_path = video_path.replace(".", "_detected.")
        stframe = st.empty()
        cap = cv2.VideoCapture(video_path)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_video_path, fourcc, 20.0, (int(cap.get(3)), int(cap.get(4))))
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            out_frame = detect_objects(model, frame, is_stream=True, conf=confidence, return_fps=show_fps)
            out.write(out_frame)
            stframe.image(out_frame, channels="BGR", use_column_width=True)
        cap.release()
        out.release()
        with open(output_video_path, "rb") as f:
            st.download_button("Download Detected Video", f, file_name="detected_video.mp4")

elif task_type == "Webcam":
    st.write("Press 'Start' to access your webcam.")
    run_webcam = st.button("Start Webcam")
    if run_webcam:
        cap = cv2.VideoCapture(0)
        stframe = st.empty()
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            out_frame = detect_objects(model, frame, is_stream=True, conf=confidence, return_fps=show_fps)
            stframe.image(out_frame, channels="BGR", use_column_width=True)
        cap.release()
