"""
Student Enrollment Script
Captures photos and enrolls students into the system
Supports webcam and mobile camera
"""

import cv2
import numpy as np
from pathlib import Path
import sys
sys.path.append('.')

from src.utils.utils import load_config
from src.utils.camera_utils import CameraSource
from src.identification.mobilenet_feature_extractor import MobileNetFeatureExtractor
from src.identification.student_database import StudentDatabase


class StudentEnrollment:
    """Interactive student enrollment system"""
    
    def __init__(self, config_path: str = 'config/config.yaml'):
        """Initialize enrollment system"""
        self.config = load_config(config_path)
        
        # Initialize components
        self.feature_extractor = MobileNetFeatureExtractor(self.config)
        self.database = StudentDatabase(self.config)
        
        print("Enrollment system initialized")
    
    def enroll_student(self, student_id: str, name: str, 
                      camera_source: int | str = 0,
                      num_photos: int = 5):
        """
        Enroll a student by capturing photos
       
        Args:
            student_id: Unique student ID
            name: Student name
            camera_source: Camera source (0 for webcam, URL for mobile)
            num_photos: Number of photos to capture
        """
        print(f"\n{'='*60}")
        print(f"ENROLLING: {name} (ID: {student_id})")
        print(f"{'='*60}")
        print(f"We'll capture {num_photos} photos for training")
        print("Instructions:")
        print("  - Look at the camera")
        print("  - Press SPACE to capture photo")
        print("  - Vary your pose slightly between photos")
        print("  - Press 'q' to cancel")
        print(f"{'='*60}\n")
        
        # Add student to database
        self.database.add_student(student_id, name)
        
        # Open camera
        camera = CameraSource(camera_source)
        
        if not camera.is_opened():
            print("ERROR: Could not open camera")
            return False
        
        photos_dir = Path(f'data/students/{student_id}')
        photos_dir.mkdir(parents=True, exist_ok=True)
        
        captured = 0
        
        while captured < num_photos:
            ret, frame = camera.read()
            
            if not ret:
                print("Failed to read frame")
                break
            
            # Display
            display_frame = frame.copy()
            
            # Progress bar
            progress = int((captured / num_photos) * 300)
            cv2.rectangle(display_frame, (50, 50), (350, 80), (50, 50, 50), -1)
            cv2.rectangle(display_frame, (50, 50), (50 + progress, 80), (0, 255, 0), -1)
            cv2.rectangle(display_frame, (50, 50), (350, 80), (255, 255, 255), 2)
            
            # Text
            cv2.putText(display_frame, f"Enrolling: {name}", (50, 120),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(display_frame, f"Photos: {captured}/{num_photos}", (50, 160),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(display_frame, "Press SPACE to capture", (50, 200),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(display_frame, "Press 'q' to cancel", (50, 230),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 100, 255), 2)
            
            cv2.imshow('Student Enrollment', display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' '):  # Space to capture
                # Save photo
                photo_path = photos_dir / f'photo_{captured}.jpg'
                cv2.imwrite(str(photo_path), frame)
                
                # Extract features
                features = self.feature_extractor.extract_features(frame)
                
                # Add to database
                self.database.add_embedding(student_id, features, str(photo_path))
                
                captured += 1
                print(f"✓ Captured photo {captured}/{num_photos}")
                
            elif key == ord('q'):
                print("Enrollment canceled")
                camera.release()
                cv2.destroyAllWindows()
                return False
        
        camera.release()
        cv2.destroyAllWindows()
        
        print(f"\n{'='*60}")
        print(f"✓ Successfully enrolled {name}")
        print(f"  Photos captured: {captured}")
        print(f"  Student ID: {student_id}")
        print(f"{'='*60}\n")
        
        return True


def main():
    """Main enrollment interface"""
    print("\n" + "="*60)
    print("STUDENT ENROLLMENT SYSTEM")
    print("="*60)
    
    # Initialize
    enrollment = StudentEnrollment()
    
    # Show database stats
    stats = enrollment.database.get_stats()
    print(f"\nCurrent database:")
    print(f"  Students: {stats['num_students']}")
    print(f"  Total photos: {stats['num_embeddings']}")
    
    # Get existing students
    existing_students = enrollment.database.get_all_students()
    if existing_students:
        print(f"\nEnrolled students:")
        for s in existing_students:
            print(f"  - {s['name']} (ID: {s['student_id']}, {s['num_photos']} photos)")
    
    print("\n" + "="*60)
    
    # Camera selection
    print("\nSelect camera source:")
    print("  1. Webcam (default)")
    print("  2. Mobile camera (IP Webcam/DroidCam)")
    
    choice = input("Enter choice (1 or 2): ").strip()
    
    if choice == '2':
        print("\nMobile Camera Setup:")
        print("  1. Download 'IP Webcam' app (Android) or 'DroidCam' (iOS/Android)")
        print("  2. Start the server in the app")
        print("  3. Enter the IP address shown (e.g., http://192.168.1.5:8080)")
        camera_source = input("\nEnter camera URL: ").strip()
    else:
        camera_source = 0
    
    # Enrollment loop
    while True:
        print("\n" + "="*60)
        print("OPTIONS:")
        print("  1. Enroll new student")
        print("  2. View enrolled students")
        print("  3. Exit")
        
        option = input("\nSelect option: ").strip()
        
        if option == '1':
            student_id = input("\nEnter student ID: ").strip()
            name = input("Enter student name: ").strip()
            
            if student_id and name:
                num_photos = input("Number of photos (default 5): ").strip()
                num_photos = int(num_photos) if num_photos.isdigit() else 5
                
                enrollment.enroll_student(student_id, name, camera_source, num_photos)
            else:
                print("Invalid input")
        
        elif option == '2':
            students = enrollment.database.get_all_students()
            print(f"\nEnrolled students ({len(students)}):")
            for s in students:
                print(f"  - {s['name']} (ID: {s['student_id']}, {s['num_photos']} photos)")
        
        elif option == '3':
            break
        
        else:
            print("Invalid option")
    
    print("\nGoodbye!")


if __name__ == '__main__':
    main()
