import cv2
import torch
import numpy as np
from time import sleep
from threading import Thread, Lock
import time
import os
import sys

# Add the project root to Python path to avoid import issues
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

class VideoCamera:

    def __init__(self, src=0):
        if src == 0:
            self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(src)
        
        # Load model with error handling
        try:
            model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'yolov5', 'epochs_100', 'weights.pt')
            
            if os.path.exists(model_path):
                self.model = torch.hub.load('ultralytics/yolov5', 'custom', path=model_path, force_reload=False)
                print("Custom smoke detection model loaded successfully")
            else:
                print(f"Custom model not found at: {model_path}")
                self.model = None
        except Exception as e:
            print(f"Error loading YOLOv5 model: {e}")
            self.model = None
        
        self.ret, self.frame = self.cap.read()
        self.result_frame = None

        if self.frame is not None:
            self.t = Thread(target=self.prediction, args=[self.frame])
            self.t.daemon = True
            self.t.start()

    def __del__(self):
        self.cap.release()

    def prediction(self, frame):
        try:
            if self.model is not None:
                result = self.model(frame)
                self.result_frame = np.squeeze(result.render())
            else:
                # If no model, just return the original frame
                self.result_frame = frame
        except Exception as e:
            print(f"Error in prediction: {e}")
            self.result_frame = frame
    
    def get_frame(self):
        self.ret, self.frame = self.cap.read()

        if self.frame is None:
            return None

        self.prediction(self.frame)

        return self.result_frame 


class LiveCamera:
    """Camera class for handling live browser camera frames"""
    
    def __init__(self):
        # Load the custom trained model for smoke/cigarette detection
        self.model = None
        self.model_loaded = False
        
        try:
            # Try to load the custom smoke detection model
            model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'yolov5', 'epochs_100', 'weights.pt')
            
            if os.path.exists(model_path):
                print(f"Loading custom model from: {model_path}")
                self.model = torch.hub.load('ultralytics/yolov5', 'custom', path=model_path, force_reload=False)
                self.model_loaded = True
                print("Custom smoke detection model loaded successfully")
            else:
                print(f"Custom model not found at: {model_path}")
                
        except Exception as e:
            print(f"Error loading custom smoke detection model: {e}")
            print("The app will process frames without detection until the model is fixed")
            self.model = None
            self.model_loaded = False
        
        self.latest_frame = None
        self.processed_frame = None
        self.frame_lock = Lock()
        self.last_update = time.time()
        
    def process_frame(self, frame):
        """Process a single frame with YOLO detection"""
        try:
            with self.frame_lock:
                self.latest_frame = frame.copy()
                self.last_update = time.time()
            
            # Run YOLO detection if model is available and loaded
            if self.model is not None and self.model_loaded:
                try:
                    results = self.model(frame)
                    processed = np.squeeze(results.render())
                    
                    # Add text overlay to show model status
                    cv2.putText(processed, 'Smoke Detection Active', (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                except Exception as e:
                    print(f"Error during model inference: {e}")
                    processed = frame.copy()
                    cv2.putText(processed, 'Detection Error', (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            else:
                # If no model, return frame with status message
                processed = frame.copy()
                cv2.putText(processed, 'Smoke Detection Model Not Loaded', (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(processed, 'Check console for errors', (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            
            with self.frame_lock:
                self.processed_frame = processed.copy()
            
            return processed
            
        except Exception as e:
            print(f"Error processing frame: {e}")
            return frame
    
    def get_latest_frame(self):
        """Get the latest processed frame"""
        with self.frame_lock:
            if self.processed_frame is not None:
                return self.processed_frame.copy()
            return None
    
    def get_model_info(self):
        """Get information about the loaded model"""
        if self.model is not None and self.model_loaded:
            try:
                class_names = self.model.names
                return f"Model loaded. Detecting: {list(class_names.values())}"
            except:
                return "Model loaded but class information unavailable"
        else:
            return "No model loaded"
    
    def is_active(self):
        """Check if camera has received frames recently"""
        return (time.time() - self.last_update) < 5.0  # 5 second timeout
