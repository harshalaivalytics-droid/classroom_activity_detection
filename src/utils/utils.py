"""
Utility functions for the classroom engagement system
"""

import cv2
import numpy as np
import yaml
import logging
from pathlib import Path
from typing import Dict, Any, Tuple, List
import torch


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def setup_logging(config: Dict[str, Any]) -> logging.Logger:
    """Set up logging configuration"""
    log_config = config.get('logging', {})
    log_level = getattr(logging, log_config.get('level', 'INFO'))
    log_file = log_config.get('log_file', 'logs/system.log')
    
    # Create logs directory if it doesn't exist
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    
    # Configure logging
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger('ClassroomEngagement')


def check_gpu_available() -> Tuple[bool, str]:
    """Check if GPU is available and return device info"""
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        return True, f"GPU: {device_name}"
    return False, "CPU"


def preprocess_image(image: np.ndarray, target_size: Tuple[int, int], 
                     normalize: bool = True) -> np.ndarray:
    """
    Preprocess image for model input
    
    Args:
        image: Input image (BGR format)
        target_size: Target size (width, height)
        normalize: Whether to normalize to [0, 1]
    
    Returns:
        Preprocessed image
    """
    # Resize
    resized = cv2.resize(image, target_size)
    
    # Convert to RGB
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    
    # Normalize
    if normalize:
        rgb = rgb.astype(np.float32) / 255.0
    
    return rgb


def draw_bounding_box(image: np.ndarray, bbox: List[int], label: str = "", 
                      color: Tuple[int, int, int] = (0, 255, 0), 
                      thickness: int = 2) -> np.ndarray:
    """
    Draw bounding box on image
    
    Args:
        image: Input image
        bbox: Bounding box [x1, y1, x2, y2]
        label: Label text
        color: Box color (BGR)
        thickness: Line thickness
    
    Returns:
        Image with bounding box
    """
    x1, y1, x2, y2 = map(int, bbox)
    
    # Draw rectangle
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    
    # Draw label
    if label:
        # Get text size
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        
        # Draw background rectangle for text
        cv2.rectangle(
            image, 
            (x1, y1 - text_height - 10), 
            (x1 + text_width, y1), 
            color, 
            -1
        )
        
        # Draw text
        cv2.putText(
            image, 
            label, 
            (x1, y1 - 5), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.6, 
            (255, 255, 255), 
            2
        )
    
    return image


def draw_keypoints(image: np.ndarray, keypoints: np.ndarray, 
                   connections: List[Tuple[int, int]] = None,
                   color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
    """
    Draw pose keypoints and skeleton on image
    
    Args:
        image: Input image
        keypoints: Keypoints array [N, 3] (x, y, confidence)
        connections: List of keypoint pairs to connect
        color: Drawing color (BGR)
    
    Returns:
        Image with keypoints drawn
    """
    # COCO skeleton connections
    if connections is None:
        connections = [
            (0, 1), (0, 2), (1, 3), (2, 4),  # Head
            (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # Arms
            (5, 11), (6, 12), (11, 12),  # Torso
            (11, 13), (13, 15), (12, 14), (14, 16)  # Legs
        ]
    
    # Draw connections
    for start_idx, end_idx in connections:
        if (start_idx < len(keypoints) and end_idx < len(keypoints) and
            keypoints[start_idx][2] > 0.3 and keypoints[end_idx][2] > 0.3):
            
            start_point = (int(keypoints[start_idx][0]), int(keypoints[start_idx][1]))
            end_point = (int(keypoints[end_idx][0]), int(keypoints[end_idx][1]))
            cv2.line(image, start_point, end_point, color, 2)
    
    # Draw keypoints
    for kp in keypoints:
        if kp[2] > 0.3:  # Confidence threshold
            center = (int(kp[0]), int(kp[1]))
            cv2.circle(image, center, 4, color, -1)
    
    return image


def compute_iou(box1: List[float], box2: List[float]) -> float:
    """
    Compute Intersection over Union (IoU) between two bounding boxes
    
    Args:
        box1: [x1, y1, x2, y2]
        box2: [x1, y1, x2, y2]
    
    Returns:
        IoU value
    """
    # Get intersection coordinates
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    # Compute intersection area
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    
    # Compute union area
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = box1_area + box2_area - intersection
    
    # Compute IoU
    iou = intersection / union if union > 0 else 0
    return iou


def crop_image(image: np.ndarray, bbox: List[int], padding: int = 0) -> np.ndarray:
    """
    Crop region from image based on bounding box
    
    Args:
        image: Input image
        bbox: Bounding box [x1, y1, x2, y2]
        padding: Padding pixels around bounding box
    
    Returns:
        Cropped image
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(int, bbox)
    
    # Add padding
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(w, x2 + padding)
    y2 = min(h, y2 + padding)
    
    return image[y1:y2, x1:x2]


def calculate_angle(point1: np.ndarray, point2: np.ndarray, point3: np.ndarray) -> float:
    """
    Calculate angle between three points (in degrees)
    
    Args:
        point1, point2, point3: Points as [x, y] or [x, y, conf]
    
    Returns:
        Angle in degrees
    """
    # Extract x, y coordinates
    p1 = point1[:2]
    p2 = point2[:2]
    p3 = point3[:2]
    
    # Calculate vectors
    v1 = p1 - p2
    v2 = p3 - p2
    
    # Calculate angle
    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
    
    return np.degrees(angle)


def moving_average(data: List[float], window_size: int = 5) -> List[float]:
    """
    Compute moving average for smoothing
    
    Args:
        data: Input data
        window_size: Window size for averaging
    
    Returns:
        Smoothed data
    """
    if len(data) < window_size:
        return data
    
    smoothed = []
    for i in range(len(data)):
        start = max(0, i - window_size + 1)
        smoothed.append(np.mean(data[start:i+1]))
    
    return smoothed


class FPSCounter:
    """FPS counter for performance monitoring"""
    
    def __init__(self, window_size: int = 30):
        self.window_size = window_size
        self.timestamps = []
        
    def update(self) -> float:
        """Update FPS counter and return current FPS"""
        import time
        current_time = time.time()
        self.timestamps.append(current_time)
        
        # Keep only recent timestamps
        if len(self.timestamps) > self.window_size:
            self.timestamps.pop(0)
        
        # Calculate FPS
        if len(self.timestamps) > 1:
            time_diff = self.timestamps[-1] - self.timestamps[0]
            fps = (len(self.timestamps) - 1) / time_diff if time_diff > 0 else 0
        else:
            fps = 0
        
        return fps


def ensure_dir(directory: str) -> Path:
    """Ensure directory exists, create if not"""
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_color_by_engagement(engagement_class: str, config: Dict[str, Any]) -> Tuple[int, int, int]:
    """Get color for engagement class from config"""
    colors = config.get('visualization', {}).get('colors', {})
    return tuple(colors.get(engagement_class, [128, 128, 128]))


def get_color_by_activity(activity_class: str, config: Dict[str, Any]) -> Tuple[int, int, int]:
    """Get color for activity class from config"""
    colors = config.get('visualization', {}).get('colors', {})
    return tuple(colors.get(activity_class, [128, 128, 128]))

