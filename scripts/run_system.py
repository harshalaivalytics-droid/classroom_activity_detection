"""
Main System - Real-Time Classroom Engagement Monitoring
Integrates all components for live monitoring
"""

import cv2
import numpy as np
import sys
sys.path.append('.')

from src.utils.utils import load_config, FPSCounter, get_color_by_engagement
from src.utils.camera_utils import CameraSource
from src.detection.detection_module import PersonDetector
from src.identification.mobilenet_feature_extractor import MobileNetFeatureExtractor
from src.identification.svm_classifier import SSASVMClassifier
from src.engagement.pose_estimator import PoseEstimator
from src.engagement.pose_features import PoseFeatureExtractor
from src.engagement.activity_classifier import ActivityClassifier
from pathlib import Path


class ClassroomEngagementSystem:
    """Main system integrating all components"""
    
    def __init__(self, config_path: str = 'config/config.yaml'):
        """Initialize system"""
        print("Initializing Classroom Engagement System...")
        
        # Load config
        self.config = load_config(config_path)
        
        # Initialize components
        print("  Loading detection model...")
        self.detector = PersonDetector(self.config)
        
        print("  Loading feature extractor...")
        self.feature_extractor = MobileNetFeatureExtractor(self.config)
        
        print("  Loading identification model...")
        self.svm_classifier = SSASVMClassifier(self.config)
        
        # Load trained SVM
        model_path = 'data/models/svm_classifier.pkl'
        if Path(model_path).exists():
            self.svm_classifier.load_model(model_path)
            print(f"  Loaded SVM model: {model_path}")
        else:
            print(f"  WARNING: No trained SVM found at {model_path}")
            print(f"  Run 'python scripts/train_svm.py' first")
        
        print("  Loading pose estimator...")
        self.pose_estimator = PoseEstimator(self.config)
        
        print("  Loading pose feature extractor...")
        self.pose_feature_extractor = PoseFeatureExtractor(self.config)
        
        print("  Loading activity classifier...")
        self.activity_classifier = ActivityClassifier(self.config)
        
        self.fps_counter = FPSCounter()
        
        print("✓ System initialized successfully!\n")
    
    def process_frame(self, frame: np.ndarray) -> tuple:
        """
        Process a single frame
        
        Returns:
            (detections, identities, activities, vis_frame)
        """
        # 1. Detect persons
        detections = self.detector.detect(frame)
        
        identities = []
        activities = []
        
        # 2. Process each detection
        for idx, det in enumerate(detections):
            bbox = det['bbox']
            
            # Extract person crop
            crops = self.detector.get_person_crops(frame, [det])
            
            if not crops:
                identities.append(("Unknown", 0.0))
                activities.append(("reading", 0.5))
                continue
            
            crop, _ = crops[0]
            
            # 3. Identify person
            features = self.feature_extractor.extract_features(crop)
            identity, id_conf = self.svm_classifier.predict(features)
            identities.append((identity, id_conf))
            
            # 4. Estimate pose and activity
            keypoints = self.pose_estimator.estimate_pose(frame, bbox)
            pose_features = self.pose_feature_extractor.extract_features(keypoints, track_id=idx)
            activity, act_conf = self.activity_classifier.predict(pose_features)
            activities.append((activity, act_conf))
        
        # 5. Visualize
        vis_frame = self.visualize(frame, detections, identities, activities)
        
        return detections, identities, activities, vis_frame
    
    def visualize(self, frame: np.ndarray, detections: list, 
                  identities: list, activities: list) -> np.ndarray:
        """Visualize results on frame"""
        vis_frame = frame.copy()
        
        for idx, det in enumerate(detections):
            bbox = det['bbox']
            
            if idx < len(identities) and idx < len(activities):
                identity, id_conf = identities[idx]
                activity, act_conf = activities[idx]
                
                # Get color based on activity
                color = self._get_activity_color(activity)
                
                # Draw bounding box
                x1, y1, x2, y2 = map(int, bbox)
                cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
                
                # Draw labels
                label1 = f"{identity}"
                label2 = f"{activity} ({act_conf:.2f})"
                
                # Background for text
                (w1, h1), _ = cv2.getTextSize(label1, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                (w2, h2), _ = cv2.getTextSize(label2, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                
                cv2.rectangle(vis_frame, (x1, y1 - h1 - h2 - 20), 
                            (x1 + max(w1, w2) + 10, y1), color, -1)
                
                # Text
                cv2.putText(vis_frame, label1, (x1 + 5, y1 - h2 - 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(vis_frame, label2, (x1 + 5, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return vis_frame
    
    def _get_activity_color(self, activity: str) -> tuple:
        """Get color for activity category (BGR)"""
        color_map = {
            'sleeping': (0, 0, 255),         # Red
            'using_mobile': (255, 0, 255),   # Magenta
            'reading': (0, 255, 255),        # Yellow
            'writing': (0, 255, 0),          # Green
            'sitting': (200, 200, 200),      # Light Gray
            'hand_raising': (0, 255, 128)    # Bright Green
        }
        return color_map.get(activity, (128, 128, 128))
    
    def run(self, camera_source: int | str = 0, output_video: str = None):
        """Run the system
        
        Args:
            camera_source: Camera device ID, URL, or video file path
            output_video: Optional path to save output video
        """
        print("="*60)
        print("STARTING CLASSROOM ENGAGEMENT SYSTEM")
        print("="*60)
        print("Press 'q' to quit")
        if output_video:
            print(f"Saving output to: {output_video}")
        print("="*60 + "\n")
        
        # Open camera
        camera = CameraSource(camera_source)
        
        if not camera.is_opened():
            print("ERROR: Could not open camera")
            return
        
        print(f"Camera: {camera.get_resolution()} @ {camera.get_fps():.1f} FPS")
        
        # Setup video writer if output path provided
        video_writer = None
        if output_video:
            width, height = camera.get_resolution()
            # Add panel height to output video
            output_height = height + 120  # Panel height
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            fps_out = camera.get_fps()
            video_writer = cv2.VideoWriter(output_video, fourcc, fps_out, 
                                          (width, output_height))
            if video_writer.isOpened():
                print(f"✓ Recording to: {output_video}")
            else:
                print(f"⚠ Failed to create video writer")
                video_writer = None
        
        print("Processing...\n")
        
        # Main loop
        while True:
            ret, frame = camera.read()
            
            if not ret:
                print("Failed to read frame")
                break
            
            # Process frame
            detections, identities, activities, vis_frame = self.process_frame(frame)
            
            # Calculate stats
            fps = self.fps_counter.update()
            num_students = len(detections)
            
            # Activity distribution
            activity_counts = {}
            for act, _ in activities:
                activity_counts[act] = activity_counts.get(act, 0) + 1
            
            # Draw stats panel
            panel_height = 120
            panel = np.zeros((panel_height, vis_frame.shape[1], 3), dtype=np.uint8)
            panel[:] = (50, 50, 50)
            
            cv2.putText(panel, f"FPS: {fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(panel, f"Students: {num_students}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(panel, "Activity Distribution:", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Activity distribution display
            x_offset = 350
            for act_type in ['hand_raising', 'writing', 'reading', 'sitting', 'using_mobile', 'sleeping']:
                count = activity_counts.get(act_type, 0)
                if count > 0:  # Only show active activities
                    color = self._get_activity_color(act_type)
                    text = f"{act_type}: {count}"
                    cv2.putText(panel, text, (x_offset, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    x_offset += 150
                    if x_offset > 1100:  # Wrap to second row
                        x_offset = 350
                        y_offset = 60
                        cv2.putText(panel, text, (x_offset, y_offset),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                        x_offset += 150
            
            # Combine panel and frame
            combined = np.vstack([panel, vis_frame])
            
            # Save frame if recording
            if video_writer is not None:
                video_writer.write(combined)
            
            # Display
            cv2.imshow('Classroom Engagement System', combined)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        camera.release()
        if video_writer is not None:
            video_writer.release()
            print(f"\n✓ Video saved to: {output_video}")
        cv2.destroyAllWindows()
        
        print("\nSystem stopped")


def main():
    """Main entry point"""
    print("\n" + "="*60)
    print("CLASSROOM ENGAGEMENT MONITORING SYSTEM")
    print("="*60)
    
    # Check for trained model
    model_path = Path('data/models/svm_classifier.pkl')
    if not model_path.exists():
        print("\n⚠️  WARNING: No trained SVM model found!")
        print("Please enroll students and train the model first:")
        print("  1. python scripts/enroll_students.py")  
        print("  2. python scripts/train_svm.py")
        print("\nContinuing anyway for testing purposes...")
        input("Press Enter to continue...")
    
    # Camera selection
    print("\nSelect camera source:")
    print("  1. Webcam")
    print("  2. Mobile camera (IP Webcam/DroidCam)")
    print("  3. Video file")
    
    choice = input("\nEnter choice (1-3): ").strip()
    
    if choice == '2':
        print("\nEnter mobile camera URL (e.g., http://192.168.1.5:8080):")
        camera_source = input("URL: ").strip()
    elif choice == '3':
        print("\nEnter video file path:")
        camera_source = input("Path: ").strip()
    else:
        camera_source = 0
    
    # Ask about saving output
    output_video = None
    save_output = input("\nSave output video? (y/n): ").strip().lower()
    if save_output == 'y':
        default_output = "output/processed_video.mp4"
        output_path = input(f"Output path (default: {default_output}): ").strip()
        output_video = output_path if output_path else default_output
        
        # Create output directory if needed
        Path(output_video).parent.mkdir(parents=True, exist_ok=True)
    
    # Initialize and run system
    system = ClassroomEngagementSystem()
    system.run(camera_source, output_video)


if __name__ == '__main__':
    main()
