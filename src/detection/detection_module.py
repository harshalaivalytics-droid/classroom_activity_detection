"""
Person Detection Module using YOLOv8-M
Implements detection pipeline for identifying persons in classroom
"""

import cv2
import numpy as np
from ultralytics import YOLO
import torch
from typing import List, Tuple, Dict, Any
from pathlib import Path


class PersonDetector:
    """
    Person detector using YOLOv8-M model
    Detects all persons in a frame and returns bounding boxes
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize person detector
        
        Args:
            config: Configuration dictionary
        """
        self.config = config['detection']
        self.model_path = self.config.get('model', 'yolov8m.pt')
        self.confidence = self.config.get('confidence', 0.5)
        self.iou_threshold = self.config.get('iou_threshold', 0.45)
        self.input_size = self.config.get('input_size', 640)
        self.device = self.config.get('device', 0)
        self.half_precision = self.config.get('half_precision', True)
        
        # Load YOLO model
        self.model = self._load_model()
        
        # Person class ID in COCO dataset
        self.person_class_id = 0
        
    def _load_model(self) -> YOLO:
        """Load YOLOv8-M model"""
        print(f"Loading YOLOv8-M model from {self.model_path}...")
        model = YOLO(self.model_path)
        
        # Set device
        if isinstance(self.device, int) and torch.cuda.is_available():
            model.to(f'cuda:{self.device}')
            print(f"Using GPU: {torch.cuda.get_device_name(self.device)}")
            
            # Note: YOLO will handle FP16 automatically during inference if half=True is passed
            if self.half_precision:
                print("FP16 half precision will be used during inference")
        else:
            model.to('cpu')
            print("Using CPU")
        
        return model
    
    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect persons in frame
        
        Args:
            frame: Input image (BGR format)
        
        Returns:
            List of detections, each containing:
                - bbox: [x1, y1, x2, y2]
                - confidence: detection confidence
                - class_id: always 0 (person)
        """
        # Run inference
        results = self.model(
            frame,
            conf=self.confidence,
            iou=self.iou_threshold,
            imgsz=self.input_size,
            classes=[self.person_class_id],  # Only detect persons
            half=self.half_precision,  # Use FP16 if enabled
            verbose=False
        )
        
        # Parse results
        detections = []
        for result in results:
            boxes = result.boxes
            
            for box in boxes:
                # Get bounding box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())
                
                detection = {
                    'bbox': [float(x1), float(y1), float(x2), float(y2)],
                    'confidence': conf,
                    'class_id': cls_id
                }
                detections.append(detection)
        
        return detections
    
    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Dict[str, Any]]]:
        """
        Detect persons in batch of frames
        
        Args:
            frames: List of input images
        
        Returns:
            List of detection lists for each frame
        """
        # Run batch inference
        results = self.model(
            frames,
            conf=self.confidence,
            iou=self.iou_threshold,
            imgsz=self.input_size,
            classes=[self.person_class_id],
            half=self.half_precision,  # Use FP16 if enabled
            verbose=False
        )
        
        # Parse results for each frame
        all_detections = []
        for result in results:
            frame_detections = []
            boxes = result.boxes
            
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())
                
                detection = {
                    'bbox': [float(x1), float(y1), float(x2), float(y2)],
                    'confidence': conf,
                    'class_id': cls_id
                }
                frame_detections.append(detection)
            
            all_detections.append(frame_detections)
        
        return all_detections
    
    def visualize_detections(self, frame: np.ndarray, detections: List[Dict[str, Any]], 
                            color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
        """
        Draw detection bounding boxes on frame
        
        Args:
            frame: Input image
            detections: List of detections
            color: Box color (BGR)
        
        Returns:
            Image with drawn bounding boxes
        """
        vis_frame = frame.copy()
        
        for det in detections:
            bbox = det['bbox']
            conf = det['confidence']
            
            # Draw bounding box
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw confidence
            label = f"Person {conf:.2f}"
            (text_width, text_height), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            cv2.rectangle(
                vis_frame, 
                (x1, y1 - text_height - 10), 
                (x1 + text_width, y1), 
                color, 
                -1
            )
            cv2.putText(
                vis_frame, label, (x1, y1 - 5), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
            )
        
        return vis_frame
    
    def get_person_crops(self, frame: np.ndarray, detections: List[Dict[str, Any]], 
                        padding: int = 10) -> List[Tuple[np.ndarray, List[float]]]:
        """
        Extract person crops from frame based on detections
        
        Args:
            frame: Input image
            detections: List of detections
            padding: Padding around bounding box
        
        Returns:
            List of (cropped_image, bbox) tuples
        """
        h, w = frame.shape[:2]
        crops = []
        
        for det in detections:
            bbox = det['bbox']
            x1, y1, x2, y2 = map(int, bbox)
            
            # Add padding
            x1 = max(0, x1 - padding)
            y1 = max(0, y1 - padding)
            x2 = min(w, x2 + padding)
            y2 = min(h, y2 + padding)
            
            # Crop region
            crop = frame[y1:y2, x1:x2]
            
            if crop.size > 0:  # Ensure crop is valid
                crops.append((crop, bbox))
        
        return crops


# Test function
def test_detector():
    """Test the person detector with webcam"""
    import sys
    sys.path.append('.')
    from src.utils.utils import load_config, FPSCounter
    
    # Load config
    config = load_config('config/config.yaml')
    
    # Initialize detector
    detector = PersonDetector(config)
    print("Detector initialized successfully")
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    fps_counter = FPSCounter()
    
    print("Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect persons
        detections = detector.detect(frame)
        
        # Visualize
        vis_frame = detector.visualize_detections(frame, detections)
        
        # Show FPS
        fps = fps_counter.update()
        cv2.putText(vis_frame, f"FPS: {fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(vis_frame, f"Persons: {len(detections)}", (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow('Person Detection', vis_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    test_detector()
