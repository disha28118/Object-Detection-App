
import torch
import cv2
import time
from ultralytics import YOLO

def load_model(model_path='yolov8n.pt'):
    return YOLO(model_path)

def detect_objects(model, source, is_stream=False, conf=0.25, return_fps=False, save_path=None):
    start_time = time.time()
    
    if is_stream:
        results = model(source, conf=conf)[0]
        annotated = results.plot()
        end_time = time.time()
        if return_fps:
            fps = 1 / (end_time - start_time + 1e-6)
            cv2.putText(annotated, f"FPS: {fps:.2f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        return annotated
    else:
        results = model(source, conf=conf)
        img = results[0].plot()
        if save_path:
            cv2.imwrite(save_path, img)
        return img
