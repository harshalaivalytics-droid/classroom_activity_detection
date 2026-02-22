"""
Camera utilities for webcam, mobile camera (IP Webcam), and video file support
Supports multiple camera sources for classroom monitoring
"""

import cv2
import numpy as np
from typing import Optional, Tuple, Union
import requests
from io import BytesIO
import logging


class CameraSource:
    """
    Unified camera source handler
    Supports: webcam, mobile camera (IP Webcam/DroidCam), and video files
    """
    
    def __init__(self, source: Union[int, str] = 0, 
                 source_type: str = "auto",
                 resolution: Tuple[int, int] = (1280, 720)):
        """
        Initialize camera source
        
        Args:
            source: Camera source
                - int: Webcam index (0, 1, 2, ...)
                - str: IP camera URL or video file path
            source_type: 'webcam', 'ip_camera', 'video', or 'auto'
            resolution: Target resolution (width, height)
        """
        self.source = source
        self.source_type = source_type
        self.resolution = resolution
        self.cap = None
        self.is_ip_camera = False
        
        self.logger = logging.getLogger('CameraSource')
        
        # Detect source type
        if source_type == "auto":
            self.source_type = self._detect_source_type()
        
        # Initialize capture
        self._initialize_capture()
    
    def _detect_source_type(self) -> str:
        """Auto-detect source type"""
        if isinstance(self.source, int):
            return "webcam"
        elif isinstance(self.source, str):
            if self.source.startswith('http://') or self.source.startswith('https://'):
                return "ip_camera"
            elif self.source.endswith(('.mp4', '.avi', '.mov', '.mkv')):
                return "video"
            else:
                return "webcam"
        return "webcam"
    
    def _initialize_capture(self):
        """Initialize video capture based on source type"""
        if self.source_type == "ip_camera":
            self.is_ip_camera = True
            self.logger.info(f"Initializing IP camera: {self.source}")
            # IP cameras use different handling
            
        elif self.source_type == "video":
            self.cap = cv2.VideoCapture(self.source)
            if self.cap.isOpened():
                self.logger.info(f"Opened video file: {self.source}")
            else:
                raise ValueError(f"Could not open video file: {self.source}")
                
        else:  # webcam
            self.cap = cv2.VideoCapture(self.source)
            if self.cap.isOpened():
                # Set resolution
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
                self.logger.info(f"Opened webcam {self.source}")
            else:
                raise ValueError(f"Could not open webcam {self.source}")
    
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read frame from camera source
        
        Returns:
            (success, frame)
        """
        if self.is_ip_camera:
            return self._read_ip_camera()
        else:
            return self.cap.read()
    
    def _read_ip_camera(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read frame from IP camera (mobile camera)"""
        try:
            # For IP Webcam app, append /shot.jpg or /video for stream
            if not self.source.endswith('/shot.jpg') and not 'video' in self.source:
                url = self.source.rstrip('/') + '/shot.jpg'
            else:
                url = self.source
            
            # Get image from URL
            response = requests.get(url, timeout=5)
            
            if response.status_code == 200:
                # Convert to numpy array
                img_array = np.asarray(bytearray(response.content), dtype=np.uint8)
                frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                
                if frame is not None:
                    # Resize if needed
                    if frame.shape[1] != self.resolution[0] or frame.shape[0] != self.resolution[1]:
                        frame = cv2.resize(frame, self.resolution)
                    return True, frame
                    
            return False, None
            
        except Exception as e:
            self.logger.error(f"Error reading IP camera: {e}")
            return False, None
    
    def release(self):
        """Release camera resources"""
        if self.cap is not None:
            self.cap.release()
            self.logger.info("Camera released")
    
    def is_opened(self) -> bool:
        """Check if camera is opened"""
        if self.is_ip_camera:
            # Try to read one frame
            ret, _ = self.read()
            return ret
        else:
            return self.cap.isOpened() if self.cap else False
    
    def get_fps(self) -> float:
        """Get camera FPS"""
        if self.is_ip_camera:
            return 30.0  # Default for IP cameras
        elif self.cap:
            return self.cap.get(cv2.CAP_PROP_FPS)
        return 0.0
    
    def get_resolution(self) -> Tuple[int, int]:
        """Get actual resolution"""
        if self.is_ip_camera:
            return self.resolution
        elif self.cap:
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            return (width, height)
        return (0, 0)


def get_available_cameras() -> list:
    """
    Get list of available webcams
    
    Returns:
        List of available camera indices
    """
    available = []
    for i in range(10):  # Check first 10 indices
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            available.append(i)
            cap.release()
    return available


def test_camera_source():
    """Test camera source with webcam and instructions for mobile"""
    print("=" * 60)
    print("CAMERA SOURCE TEST")
    print("=" * 60)
    
    # Check available webcams
    cameras = get_available_cameras()
    print(f"\nAvailable webcams: {cameras}")
    
    print("\n" + "=" * 60)
    print("HOW TO USE MOBILE CAMERA:")
    print("=" * 60)
    print("1. Download 'IP Webcam' app from Play Store (Android)")
    print("   or 'DroidCam' for iOS/Android")
    print("\n2. Open the app and start the server")
    print("\n3. Note the IP address shown (e.g., http://192.168.1.5:8080)")
    print("\n4. Use this URL in the code:")
    print("   camera = CameraSource('http://192.168.1.5:8080')")
    print("=" * 60)
    
    # Test with webcam
    print("\nTesting with webcam...")
    print("Press 'q' to quit, 'm' for mobile camera instructions")
    
    try:
        camera = CameraSource(0)  # Webcam
        print(f"Resolution: {camera.get_resolution()}")
        print(f"FPS: {camera.get_fps()}")
        
        while True:
            ret, frame = camera.read()
            
            if not ret:
                print("Failed to read frame")
                break
            
            # Display
            cv2.putText(frame, "Webcam Test - Press 'q' to quit", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, "Press 'm' for mobile camera setup", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            cv2.imshow('Camera Test', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('m'):
                print("\n" + "=" * 60)
                print("MOBILE CAMERA EXAMPLE CODE:")
                print("=" * 60)
                print("from src.utils.camera_utils import CameraSource")
                print("\n# Replace with your mobile IP address")
                print("camera = CameraSource('http://192.168.1.5:8080')")
                print("\nwhile True:")
                print("    ret, frame = camera.read()")
                print("    if ret:")
                print("        cv2.imshow('Mobile Camera', frame)")
                print("    if cv2.waitKey(1) & 0xFF == ord('q'):")
                print("        break")
                print("\ncamera.release()")
                print("=" * 60)
        
        camera.release()
        cv2.destroyAllWindows()
        
    except Exception as e:
        print(f"Error: {e}")
        print("\nIf webcam not available, you can use mobile camera.")
        print("See instructions above.")


if __name__ == '__main__':
    test_camera_source()
