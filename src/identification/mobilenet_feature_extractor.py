"""
MobileNet Feature Extractor for Person Identification
Extracts 1280-dimensional feature embeddings from person images
Part of Fan et al. 2025 MobileNet+SSA-SVM approach
"""

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
import cv2
from typing import List, Dict, Any
from pathlib import Path


class MobileNetFeatureExtractor:
    """
    Feature extractor using MobileNetV3-Large
    Extracts normalized 1280-dim embeddings for person identification
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize MobileNet feature extractor
        
        Args:
            config: Configuration dictionary
        """
        self.config = config['identification']
        self.model_name = self.config.get('mobilenet_version', 'mobilenet_v3_large')
        self.feature_dim = self.config.get('feature_dim', 1280)
        self.image_size = self.config.get('image_size', 224)
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        
        # Load model
        self.model = self._load_model()
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet mean
                std=[0.229, 0.224, 0.225]    # ImageNet std
            )
        ])
        
        print(f"MobileNet Feature Extractor initialized on {self.device}")
    
    def _load_model(self) -> nn.Module:
        """Load MobileNetV3-Large and modify for feature extraction"""
        print(f"Loading {self.model_name}...")
        
        # Load pretrained MobileNetV3-Large
        if self.model_name == 'mobilenet_v3_large':
            model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V1)
        elif self.model_name == 'mobilenet_v3_small':
            model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        else:
            raise ValueError(f"Unknown model: {self.model_name}")
        
        # Remove classifier head, keep feature layers
        # MobileNetV3 structure: features -> avgpool -> classifier
        # We want the output after avgpool (1280-dim for large, 576-dim for small)
        self.feature_extractor = nn.Sequential(
            model.features,
            model.avgpool
        )
        
        self.feature_extractor.eval()
        self.feature_extractor.to(self.device)
        
        # Set to evaluation mode
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        
        return self.feature_extractor
    
    def extract_features(self, image: np.ndarray) -> np.ndarray:
        """
        Extract feature embedding from a single image
        
        Args:
            image: Input image (BGR format)
        
        Returns:
            Normalized feature vector (1280-dim for MobileNetV3-Large)
        """
        # Convert BGR to RGB
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image
        
        # Preprocess
        input_tensor = self.transform(image_rgb).unsqueeze(0).to(self.device)
        
        # Extract features
        with torch.no_grad():
            features = self.model(input_tensor)
            
            # Flatten if needed
            if len(features.shape) > 2:
                features = features.view(features.size(0), -1)
            
            # L2 normalize
            features = nn.functional.normalize(features, p=2, dim=1)
        
        # Convert to numpy
        features_np = features.cpu().numpy().flatten()
        
        return features_np
    
    def extract_features_batch(self, images: List[np.ndarray], batch_size: int = 16) -> np.ndarray:
        """
        Extract features from batch of images
        
        Args:
            images: List of input images (BGR format)
            batch_size: Batch size for processing
        
        Returns:
            Array of feature vectors [N, 1280]
        """
        all_features = []
        
        # Process in batches
        for i in range(0, len(images), batch_size):
            batch_images = images[i:i+batch_size]
            
            # Preprocess batch
            batch_tensors = []
            for img in batch_images:
                if len(img.shape) == 3 and img.shape[2] == 3:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                else:
                    img_rgb = img
                
                tensor = self.transform(img_rgb)
                batch_tensors.append(tensor)
            
            # Stack tensors
            batch_tensor = torch.stack(batch_tensors).to(self.device)
            
            # Extract features
            with torch.no_grad():
                features = self.model(batch_tensor)
                
                # Flatten if needed
                if len(features.shape) > 2:
                    features = features.view(features.size(0), -1)
                
                # L2 normalize
                features = nn.functional.normalize(features, p=2, dim=1)
            
            # Convert to numpy
            features_np = features.cpu().numpy()
            all_features.append(features_np)
        
        # Concatenate all batches
        all_features = np.vstack(all_features)
        
        return all_features
    
    def compute_similarity(self, features1: np.ndarray, features2: np.ndarray) -> float:
        """
        Compute cosine similarity between two feature vectors
        
        Args:
            features1: First feature vector
            features2: Second feature vector
        
        Returns:
            Cosine similarity [-1, 1]
        """
        # Cosine similarity
        similarity = np.dot(features1, features2)
        return float(similarity)
    
    def compute_similarity_matrix(self, features1: np.ndarray, features2: np.ndarray) -> np.ndarray:
        """
        Compute pairwise similarity matrix
        
        Args:
            features1: Feature matrix [N, D]
            features2: Feature matrix [M, D]
        
        Returns:
            Similarity matrix [N, M]
        """
        # Matrix multiplication for pairwise cosine similarity
        similarity_matrix = np.dot(features1, features2.T)
        return similarity_matrix


# Test function
def test_feature_extractor():
    """Test the MobileNet feature extractor"""
    import sys
    sys.path.append('.')
    from src.utils.utils import load_config
    
    # Load config
    config = load_config('config/config.yaml')
    
    # Initialize extractor
    extractor = MobileNetFeatureExtractor(config)
    print("Feature extractor initialized successfully")
    
    # Test with webcam
    cap = cv2.VideoCapture(0)
    
    print("Press 's' to capture and extract features, 'q' to quit")
    
    saved_features = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Display frame
        cv2.putText(frame, f"Saved features: {len(saved_features)}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, "Press 's' to save features", (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow('Feature Extraction Test', frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('s'):
            # Extract features
            features = extractor.extract_features(frame)
            saved_features.append(features)
            print(f"Extracted features: shape={features.shape}, norm={np.linalg.norm(features):.4f}")
            
            # Compare with previous features
            if len(saved_features) > 1:
                sim = extractor.compute_similarity(saved_features[-1], saved_features[-2])
                print(f"Similarity with previous: {sim:.4f}")
        
        elif key == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    test_feature_extractor()
