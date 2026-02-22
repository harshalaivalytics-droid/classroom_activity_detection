"""
Pose Estimation Module using YOLOv8-Pose
Extracts 17 COCO keypoints for engagement analysis
"""

import cv2
import numpy as np
from ultralytics import YOLO
import torch
from typing import List, Dict, Any, Tuple
from pathlib import Path


class PoseEstimator:
    """
    Pose estimator using YOLOv8-Pose
    Detects 17 COCO keypoints for human pose
    """
    
    KEYPOINT_NAMES = [
        'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
        'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
        'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
        'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
    ]
    
    # Skeleton connections for visualization
    SKELETON = [
        (0, 1), (0, 2),  # nose to eyes
        (1, 3), (2, 4),  # eyes to ears
        (0, 5), (0, 6),  # nose to shoulders
        (5, 6),          # shoulders
        (5, 7), (7, 9),  # left arm
        (6, 8), (8, 10), # right arm
        (5, 11), (6, 12),# shoulders to hips
        (11, 12),        # hips
        (11, 13), (13, 15),  # left leg
        (12, 14), (14, 16)   # right leg
    ]
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize pose estimator
        
        Args:
            config: Configuration dictionary
        """
        self.config = config['engagement']
        self.model_path = self.config.get('pose_model', 'yolov8x-pose.pt')
        self.keypoint_threshold = self.config.get('keypoint_threshold', 0.3)
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        
        # Load model
        self.model = self._load_model()
        
    def _load_model(self) -> YOLO:
        """Load YOLOv8-Pose model"""
        print(f"Loading YOLOv8-Pose model from {self.model_path}...")
        model = YOLO(self.model_path)
        
        # Set device
        if torch.cuda.is_available():
            model.to('cuda:0')
            print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            model.to('cpu')
            print("Using CPU")
        
        return model
    
    def estimate_pose(self, image: np.ndarray, bbox: List[float] = None) -> np.ndarray:
        """
        Estimate pose keypoints for person in image
        
        Args:
            image: Input image (full frame or cropped person)
            bbox: Optional bounding box [x1, y1, x2, y2] for person
        
        Returns:
            Keypoints array [17, 3] (x, y, confidence)
        """
        # Crop to bbox if provided
        if bbox is not None:
            x1, y1, x2, y2 = map(int, bbox)
            h, w = image.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            crop = image[y1:y2, x1:x2]
        else:
            crop = image
            x1, y1 = 0, 0
        
        # Run pose estimation
        results = self.model(crop, verbose=False)
        
        # Extract keypoints
        keypoints = np.zeros((17, 3))
        
        for result in results:
            if result.keypoints is not None and len(result.keypoints) > 0:
                kpts = result.keypoints.data[0].cpu().numpy()  # First person
                
                # Adjust coordinates if cropped
                if bbox is not None:
                    kpts[:, 0] += x1
                    kpts[:, 1] += y1
                
                keypoints = kpts
                break
        
        return keypoints
    
    def estimate_pose_batch(self, images: List[np.ndarray]) -> List[np.ndarray]:
        """
        Estimate poses for batch of images
        
        Args:
            images: List of images
        
        Returns:
            List of keypoint arrays
        """
        # Run batch inference
        results = self.model(images, verbose=False)
        
        all_keypoints = []
        for result in results:
            keypoints = np.zeros((17, 3))
            
            if result.keypoints is not None and len(result.keypoints) > 0:
                keypoints = result.keypoints.data[0].cpu().numpy()
            
            all_keypoints.append(keypoints)
        
        return all_keypoints
    
    def draw_pose(self, image: np.ndarray, keypoints: np.ndarray, 
                  color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
        """
        Draw pose skeleton on image
        
        Args:
            image: Input image
            keypoints: Keypoints array [17, 3]
            color: Drawing color (BGR)
        
        Returns:
            Image with pose drawn
        """
        vis_img = image.copy()
        
        # Draw skeleton connections
        for start_idx, end_idx in self.SKELETON:
            if (keypoints[start_idx][2] > self.keypoint_threshold and 
                keypoints[end_idx][2] > self.keypoint_threshold):
                
                start_point = (int(keypoints[start_idx][0]), int(keypoints[start_idx][1]))
                end_point = (int(keypoints[end_idx][0]), int(keypoints[end_idx][1]))
                cv2.line(vis_img, start_point, end_point, color, 2)
        
        # Draw keypoints
        for i, kp in enumerate(keypoints):
            if kp[2] > self.keypoint_threshold:
                center = (int(kp[0]), int(kp[1]))
                cv2.circle(vis_img, center, 4, color, -1)
                cv2.circle(vis_img, center, 5, (255, 255, 255), 1)
        
        return vis_img
    
    def get_keypoint_dict(self, keypoints: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Convert keypoints array to named dictionary
        
        Args:
            keypoints: Keypoints array [17, 3]
        
        Returns:
            Dictionary mapping keypoint names to [x, y, conf]
        """
        keypoint_dict = {}
        for i, name in enumerate(self.KEYPOINT_NAMES):
            keypoint_dict[name] = keypoints[i]
        
        return keypoint_dict


# Test function
def test_pose_estimator():
    """Test pose estimator with webcam"""
    import sys
    sys.path.append('.')
    from src.utils.utils import load_config, FPSCounter
    from src.utils.camera_utils import CameraSource
    
    # Load config
    config = load_config('config/config.yaml')
    
    # Initialize pose estimator
    pose_estimator = PoseEstimator(config)
    print("Pose estimator initialized")
    
    # Open camera
    camera = CameraSource(0)
    fps_counter = FPSCounter()
    
    print("Press 'q' to quit")
    
    while True:
        ret, frame = camera.read()
        if not ret:
            break
        
        # Estimate pose
        keypoints = pose_estimator.estimate_pose(frame)
        
        # Draw pose
        vis_frame = pose_estimator.draw_pose(frame, keypoints)
        
        # Show FPS and keypoint count
        fps = fps_counter.update()
        visible_kpts = np.sum(keypoints[:, 2] > pose_estimator.keypoint_threshold)
        
        cv2.putText(vis_frame, f"FPS: {fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(vis_frame, f"Keypoints: {visible_kpts}/17", (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow('Pose Estimation', vis_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    camera.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    test_pose_estimator()
