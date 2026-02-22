"""
Pose Feature Extraction for Engagement Analysis
Implements Wang 2025 and JAIEA 2025 methodologies
Extracts 24-dimensional feature vector from pose keypoints
"""

import numpy as np
from typing import Dict, Any, List, Tuple
from collections import deque


class PoseFeatureExtractor:
    """
    Extract engagement-relevant features from pose keypoints
    Based on Wang 2025 and JAIEA 2025 research
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize pose feature extractor
        
        Args:
            config: Configuration dictionary
        """
        self.config = config['engagement']
        self.window_size = self.config['features'].get('window_size', 10)
        
        # Feature enable flags
        self.use_head_pose = self.config['features'].get('head_pose', True)
        self.use_body_posture = self.config['features'].get('body_posture', True)
        self.use_hand_activity = self.config['features'].get('hand_activity', True)
        self.use_temporal = self.config['features'].get('temporal', True)
        
        # Temporal buffers for each person (track_id -> deque)
        self.pose_history = {}
        
    def extract_features(self, keypoints: np.ndarray, track_id: int = 0) -> np.ndarray:
        """
        Extract 24-dimensional feature vector from pose keypoints
        
        Args:
            keypoints: Keypoints array [17, 3] (x, y, conf)
            track_id: Track ID for temporal features
        
        Returns:
            Feature vector [24]
        """
        features = []
        
        # 1. Head Pose Features (4 features)
        if self.use_head_pose:
            head_features = self._extract_head_pose_features(keypoints)
            features.extend(head_features)
        else:
            features.extend([0, 0, 0, 0])
        
        # 2. Body Posture Features (4 features)
        if self.use_body_posture:
            body_features = self._extract_body_posture_features(keypoints)
            features.extend(body_features)
        else:
            features.extend([0, 0, 0, 0])
        
        # 3. Hand Activity Features (8 features)
        if self.use_hand_activity:
            hand_features = self._extract_hand_activity_features(keypoints)
            features.extend(hand_features)
        else:
            features.extend([0] * 8)
        
        # 4. Temporal Features (8 features)
        if self.use_temporal:
            temporal_features = self._extract_temporal_features(keypoints, track_id)
            features.extend(temporal_features)
        else:
            features.extend([0] * 8)
        
        return np.array(features, dtype=np.float32)
    
    def _extract_head_pose_features(self, keypoints: np.ndarray) -> List[float]:
        """
        Extract head pose features (Wang 2025)
        
        Features:
          - Head pitch (up/down angle)
          - Head yaw (left/right angle) 
          - Head looking down (binary)
          - Head  looking up (binary)
        
        Returns:
            [head_pitch, head_yaw, looking_down, looking_up]
        """
        # Keypoint indices
        nose = keypoints[0]
        left_eye = keypoints[1]
        right_eye = keypoints[2]
        left_ear = keypoints[3]
        right_ear = keypoints[4]
        left_shoulder = keypoints[5]
        right_shoulder = keypoints[6]
        
        # Check if keypoints are valid
        if nose[2] < 0.3 or (left_shoulder[2] < 0.3 and right_shoulder[2] < 0.3):
            return [0, 0, 0, 0]
        
        # Calculate neck position (average of shoulders)
        if left_shoulder[2] > 0.3 and right_shoulder[2] > 0.3:
            neck = (left_shoulder[:2] + right_shoulder[:2]) / 2
        elif left_shoulder[2] > 0.3:
            neck = left_shoulder[:2]
        else:
            neck = right_shoulder[:2]
        
        # Head pitch (vertical angle)
        nose_to_neck = nose[:2] - neck
        vertical = np.array([0, -1])  # Up direction
        
        if np.linalg.norm(nose_to_neck) > 0:
            cos_pitch = np.dot(nose_to_neck, vertical) / np.linalg.norm(nose_to_neck)
            pitch = np.degrees(np.arccos(np.clip(cos_pitch, -1, 1))) - 90
        else:
            pitch = 0
        
        # Head yaw (horizontal angle) - using eyes/ears
        if left_ear[2] > 0.3 and right_ear[2] > 0.3:
            ear_diff = left_ear[0] - right_ear[0]
            yaw = np.degrees(np.arctan2(ear_diff, 100))  # Approximate
        elif left_eye[2] > 0.3 and right_eye[2] > 0.3:
            eye_diff = left_eye[0] - right_eye[0]
            yaw = np.degrees(np.arctan2(eye_diff, 50))
        else:
            yaw = 0
        
        # Binary flags
        looking_down = 1.0 if pitch > 30 else 0.0  # Head tilted down > 30°
        looking_up = 1.0 if pitch < -20 else 0.0   # Head tilted up > 20°
        
        return [pitch, yaw, looking_down, looking_up]
    
    def _extract_body_posture_features(self, keypoints: np.ndarray) -> List[float]:
        """
        Extract body posture features (Wang 2025)
        
        Features:
          - Shoulder alignment angle
          - Torso lean angle
          - Forward lean (binary)
          - Slouching (binary)
        
        Returns:
            [shoulder_angle, torso_lean, forward_lean, slouching]
        """
        left_shoulder = keypoints[5]
        right_shoulder = keypoints[6]
        left_hip = keypoints[11]
        right_hip = keypoints[12]
        
        # Check validity
        if (left_shoulder[2] < 0.3 or right_shoulder[2] < 0.3 or
            left_hip[2] < 0.3 or right_hip[2] < 0.3):
            return [0, 0, 0, 0]
        
        # Shoulder alignment
        shoulder_vec = right_shoulder[:2] - left_shoulder[:2]
        horizontal = np.array([1, 0])
        shoulder_angle = np.degrees(np.arctan2(shoulder_vec[1], shoulder_vec[0]))
        
        # Torso lean (spine angle)
        shoulder_mid = (left_shoulder[:2] + right_shoulder[:2]) / 2
        hip_mid = (left_hip[:2] + right_hip[:2]) / 2
        torso_vec = shoulder_mid - hip_mid
        vertical = np.array([0, -1])
        
        if np.linalg.norm(torso_vec) > 0:
            cos_lean = np.dot(torso_vec, vertical) / np.linalg.norm(torso_vec)
            torso_lean = np.degrees(np.arccos(np.clip(cos_lean, -1, 1)))
        else:
            torso_lean = 0
        
        # Forward lean: torso lean < 75° (engaged)
        forward_lean = 1.0 if torso_lean < 75 else 0.0
        
        # Slouching: torso lean > 105° (disengaged)
        slouching = 1.0 if torso_lean > 105 else 0.0
        
        return [shoulder_angle, torso_lean, forward_lean, slouching]
    
    def _extract_hand_activity_features(self, keypoints: np.ndarray) -> List[float]:
        """
        Extract hand activity features (JAIEA 2025)
        
        Features:
          - Left hand raised
          - Right hand raised
          - Left hand on face
          - Right hand on face
          - Writing/typing motion (left)
          - Writing/typing motion (right)
          - Phone usage (hands together at lap)
          - Hands clasped (resting)
        
        Returns:
            [left_raised, right_raised, left_on_face, right_on_face, 
             left_writing, right_writing, phone_usage, hands_clasped]
        """
        nose = keypoints[0]
        left_shoulder = keypoints[5]
        right_shoulder = keypoints[6]
        left_elbow = keypoints[7]
        right_elbow = keypoints[8]
        left_wrist = keypoints[9]
        right_wrist = keypoints[10]
        left_hip = keypoints[11]
        right_hip = keypoints[12]
        
        features = [0] * 8
        
        # Hand raised detection
        if left_wrist[2] > 0.3 and left_shoulder[2] > 0.3:
            # Hand is raised if wrist is above shoulder
            if left_wrist[1] < left_shoulder[1] - 20:
                features[0] = 1.0  # Left hand raised
        
        if right_wrist[2] > 0.3 and right_shoulder[2] > 0.3:
            if right_wrist[1] < right_shoulder[1] - 20:
                features[1] = 1.0  # Right hand raised
        
        # Hand on face detection
        if left_wrist[2] > 0.3 and nose[2] > 0.3:
            dist = np.linalg.norm(left_wrist[:2] - nose[:2])
            if dist < 80:  # Pixels
                features[2] = 1.0  # Left hand on face
        
        if right_wrist[2] > 0.3 and nose[2] > 0.3:
            dist = np.linalg.norm(right_wrist[:2] - nose[:2])
            if dist < 80:
                features[3] = 1.0  # Right hand on face
        
        # Writing motion: hand at desk height (hip level) with elbow bent
        if (left_wrist[2] > 0.3 and left_elbow[2] > 0.3 and 
            left_shoulder[2] > 0.3 and left_hip[2] > 0.3):
            # Check if wrist is near hip level
            if abs(left_wrist[1] - left_hip[1]) < 100:
                # Check elbow angle (writing posture)
                elbow_angle = self._calculate_angle(
                    left_shoulder[:2], left_elbow[:2], left_wrist[:2]
                )
                if 60 < elbow_angle < 120:
                    features[4] = 1.0  # Left hand writing
        
        if (right_wrist[2] > 0.3 and right_elbow[2] > 0.3 and 
            right_shoulder[2] > 0.3 and right_hip[2] > 0.3):
            if abs(right_wrist[1] - right_hip[1]) < 100:
                elbow_angle = self._calculate_angle(
                    right_shoulder[:2], right_elbow[:2], right_wrist[:2]
                )
                if 60 < elbow_angle < 120:
                    features[5] = 1.0  # Right hand writing
        
        # Phone usage: both hands close together (at any height)
        # People hold phones at lap, chest, or face level
        if (left_wrist[2] > 0.3 and right_wrist[2] > 0.3):
            hands_dist = np.linalg.norm(left_wrist[:2] - right_wrist[:2])
            
            # Hands close together indicates phone holding
            # Relaxed distance threshold to catch various phone holding postures
            if hands_dist < 150:  # Increased from 100 to catch more cases
                features[6] = 1.0  # Phone usage
        
        # Hands clasped/resting (only if not detected as phone usage)
        if (left_wrist[2] > 0.3 and right_wrist[2] > 0.3 and features[6] == 0):
            hands_dist = np.linalg.norm(left_wrist[:2] - right_wrist[:2])
            if hands_dist < 80:
                features[7] = 1.0  # Hands clasped
        
        return features
    
    def _extract_temporal_features(self, keypoints: np.ndarray, track_id: int) -> List[float]:
        """
        Extract temporal features from pose history
        
        Features:
          - Pose stability (variance over time)
          - Movement frequency
          - Static duration
          - Fidgeting (rapid small movements)
          - Head movement variance
          - Hand movement variance
          - Torso movement variance
          - Overall activity level
        
        Returns:
            [pose_stability, movement_freq, static_duration, fidgeting,
             head_var, hand_var, torso_var, activity_level]
        """
        # Initialize history for this track if needed
        if track_id not in self.pose_history:
            self.pose_history[track_id] = deque(maxlen=self.window_size)
        
        # Add current keypoints to history
        self.pose_history[track_id].append(keypoints.copy())
        
        # Need at least 3 frames for temporal features
        if len(self.pose_history[track_id]) < 3:
            return [0] * 8
        
        history = np.array(self.pose_history[track_id])  # [T, 17, 3]
        
        # 1. Pose stability (overall variance)
        coord_variance = np.var(history[:, :, :2], axis=0)  # Variance of x, y coords
        pose_stability = 1.0 / (1.0 + np.mean(coord_variance))  # Inverse variance
        
        # 2. Movement frequency (changes per second)
        movements = 0
        for i in range(1, len(history)):
            diff = np.linalg.norm(history[i, :, :2] - history[i-1, :, :2])
            if diff > 10:  # Threshold for significant movement
                movements += 1
        movement_freq = movements / len(history)
        
        # 3. Static duration (how long stable)
        is_static = pose_stability > 0.8
        static_duration = float(is_static)
        
        # 4. Fidgeting (rapid oscillations)
        diffs = np.diff(history[:, :, :2], axis=0)
        oscillations = 0
        for i in range(1, len(diffs)):
            # Check for direction change (oscillation)
            if np.sum(np.sign(diffs[i]) != np.sign(diffs[i-1])) > 10:
                oscillations += 1
        fidgeting = oscillations / max(1, len(diffs) - 1)
        
        # 5. Head movement variance
        head_indices = [0, 1, 2, 3, 4]  # Nose, eyes, ears
        head_var = np.mean(np.var(history[:, head_indices, :2], axis=0))
        
        # 6. Hand movement variance  
        hand_indices = [9, 10]  # Wrists
        hand_var = np.mean(np.var(history[:, hand_indices, :2], axis=0))
        
        # 7. Torso movement variance
        torso_indices = [5, 6, 11, 12]  # Shoulders, hips
        torso_var = np.mean(np.var(history[:, torso_indices, :2], axis=0))
        
        # 8. Overall activity level
        activity_level = movement_freq * (1 - pose_stability) 
        
        return [
            float(pose_stability),
            float(movement_freq),
            float(static_duration),
            float(fidgeting),
            float(head_var),
            float(hand_var),
            float(torso_var),
            float(activity_level)
        ]
    
    def _calculate_angle(self, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        """Calculate angle between three points in degrees"""
        v1 = p1 - p2
        v2 = p3 - p2
        
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
        angle = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))
        
        return angle
    
    def reset_history(self, track_id: int = None):
        """Reset temporal history for a track or all tracks"""
        if track_id is not None:
            if track_id in self.pose_history:
                del self.pose_history[track_id]
        else:
            self.pose_history.clear()


# Test function
def test_pose_features():
    """Test pose feature extraction"""
    import sys
    sys.path.append('.')
    from src.utils.utils import load_config, FPSCounter
    from src.utils.camera_utils import CameraSource
    from src.engagement.pose_estimator import PoseEstimator
    
    # Load config
    config = load_config('config/config.yaml')
    
    # Initialize
    pose_estimator = PoseEstimator(config)
    feature_extractor = PoseFeatureExtractor(config)
    
    print("Pose feature extractor initialized")
    print("24-dimensional feature vector")
    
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
        
        # Extract features
        features = feature_extractor.extract_features(keypoints, track_id=0)
        
        # Draw pose
        vis_frame = pose_estimator.draw_pose(frame, keypoints)
        
        # Display features
        fps = fps_counter.update()
        cv2.putText(vis_frame, f"FPS: {fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Feature highlights
        y_offset = 60
        if features[2] > 0.5:  # Looking down
            cv2.putText(vis_frame, "Looking DOWN", (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            y_offset += 30
        if features[0] > 0.5 or features[1] > 0.5:  # Hand raised
            cv2.putText(vis_frame, "HAND RAISED", (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            y_offset += 30
        if features[6] > 0.5:  # Forward lean
            cv2.putText(vis_frame, "Forward Lean (Engaged)", (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            y_offset += 30
        if features[14] > 0.5:  # Phone usage
            cv2.putText(vis_frame, "PHONE USAGE", (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        
        cv2.imshow('Pose Features', vis_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    camera.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    test_pose_features()
