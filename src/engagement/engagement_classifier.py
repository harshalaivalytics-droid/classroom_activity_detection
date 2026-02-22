"""
Engagement Classifier using Random Forest
Classifies student engagement based on pose features
Implements JAIEA 2025 methodology
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
from pathlib import Path
from typing import Dict, Any, List, Tuple
import logging


class EngagementClassifier:
    """
    Engagement classifier using Random Forest
    Classifies engagement from 24-dim pose features
    """
    
    ENGAGEMENT_CATEGORIES = [
        'highly_engaged',
        'moderately_engaged',
        'distracted',
        'disengaged',
        'phone_usage'
    ]
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize engagement classifier
        
        Args:
            config: Configuration dictionary
        """
        self.config = config['engagement']
        self.categories = self.config.get('categories', self.ENGAGEMENT_CATEGORIES)
        
        # Random Forest config
        rf_config = self.config.get('random_forest', {})
        self.n_estimators = rf_config.get('n_estimators', 100)
        self.max_depth = rf_config.get('max_depth', 15)
        self.min_samples_split = rf_config.get('min_samples_split', 5)
        
        # Model
        self.model = None
        self.label_encoder = LabelEncoder()
        self.is_trained = False
        
        self.logger = logging.getLogger('EngagementClassifier')
    
    def train(self, features: np.ndarray, labels: np.ndarray, 
             verbose: bool = True) -> Dict[str, Any]:
        """
        Train engagement classifier
        
        Args:
            features: Feature matrix [N, 24]
            labels: Label array [N] (engagement categories)
            verbose: Print training info
        
        Returns:
            Training results
        """
        self.logger.info(f"Training engagement classifier with {len(features)} samples")
        
        # Encode labels
        labels_encoded = self.label_encoder.fit_transform(labels)
        
        # Train Random Forest
        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            random_state=42,
            n_jobs=-1
        )
        
        self.model.fit(features, labels_encoded)
        self.is_trained = True
        
        # Training accuracy
        train_acc = self.model.score(features, labels_encoded)
        
        result = {
            'train_accuracy': train_acc,
            'num_samples': len(features),
            'num_classes': len(np.unique(labels)),
            'classes': self.label_encoder.classes_.tolist()
        }
        
        if verbose:
            print(f"\nEngagement Classifier Training Complete!")
            print(f"Training accuracy: {train_acc:.4f}")
            print(f"Classes: {self.label_encoder.classes_}")
        
        return result
    
    def predict(self, features: np.ndarray) -> Tuple[str, float]:
        """
        Predict engagement for single feature vector
        
        Args:
            features: Feature vector [24]
        
        Returns:
            (engagement_class, confidence)
        """
        if not self.is_trained:
            # Use rule-based heuristics if not trained
            return self._rule_based_prediction(features)
        
        # Reshape if needed
        if len(features.shape) == 1:
            features = features.reshape(1, -1)
        
        # Get probabilities
        probas = self.model.predict_proba(features)[0]
        predicted_idx = np.argmax(probas)
        confidence = probas[predicted_idx]
        
        engagement_class = self.label_encoder.classes_[predicted_idx]
        
        return engagement_class, confidence
    
    def predict_batch(self, features: np.ndarray) -> List[Tuple[str, float]]:
        """
        Predict engagement for batch of features
        
        Args:
            features: Feature matrix [N, 24]
        
        Returns:
            List of (class, confidence) tuples
        """
        if not self.is_trained:
            # Use rule-based for each
            return [self._rule_based_prediction(f) for f in features]
        
        # Get probabilities
        probas = self.model.predict_proba(features)
        
        results = []
        for proba in probas:
            predicted_idx = np.argmax(proba)
            confidence = proba[predicted_idx]
            engagement_class = self.label_encoder.classes_[predicted_idx]
            results.append((engagement_class, confidence))
        
        return results
    
    def _rule_based_prediction(self, features: np.ndarray) -> Tuple[str, float]:
        """
        Rule-based engagement prediction (fallback if not trained)
        Based on feature analysis
        
        Args:
            features: Feature vector [24]
        
        Returns:
            (engagement_class, confidence)
        """
        # Feature indices (from pose_features.py)
        looking_down = features[2]
        looking_up = features[3]
        forward_lean = features[6]
        slouching = features[7]
        hand_raised = max(features[8], features[9])
        hand_on_face = max(features[10], features[11])
        writing = max(features[12], features[13])
        phone_usage = features[14]
        pose_stability = features[16]
        activity_level = features[23]
        
        # Rule-based classification
        confidence = 0.6  # Default confidence for rule-based
        
        # Phone usage (highest priority)
        if phone_usage > 0.5:
            return 'phone_usage', 0.8
        
        # Highly engaged: hand raised, looking up, forward lean
        if hand_raised > 0.5:
            return 'highly_engaged', 0.9
        
        if looking_up > 0.5 and forward_lean > 0.5:
            return 'highly_engaged', 0.8
        
        if writing > 0.5 and pose_stability > 0.6:
            return 'highly_engaged', 0.75
        
        # Disengaged: looking down, slouching, or head on hand
        if looking_down > 0.5 and slouching > 0.5:
            return 'disengaged', 0.8
        
        if hand_on_face > 0.5 and pose_stability > 0.7:
            return 'disengaged', 0.7
        
        # Distracted: high activity, not focused
        if activity_level > 0.6 and pose_stability < 0.4:
            return 'distracted', 0.7
        
        # Moderately engaged: stable posture, neutral position
        if pose_stability > 0.5 and not slouching:
            return 'moderately_engaged', 0.6
        
        # Default
        return 'moderately_engaged', 0.5
    
    def get_engagement_score(self, engagement_class: str) -> float:
        """
        Convert engagement class to numerical score (0-1)
        
        Args:
            engagement_class: Engagement category
        
        Returns:
            Score from 0 (disengaged) to 1 (highly engaged)
        """
        score_map = {
            'highly_engaged': 1.0,
            'moderately_engaged': 0.7,
            'distracted': 0.4,
            'disengaged': 0.2,
            'phone_usage': 0.1
        }
        
        return score_map.get(engagement_class, 0.5)
    
    def save_model(self, filepath: str):
        """Save trained model"""
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        
        model_data = {
            'model': self.model,
            'label_encoder': self.label_encoder
        }
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model_data, filepath)
        self.logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load trained model"""
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.label_encoder = model_data['label_encoder']
        self.is_trained = True
        
        self.logger.info(f"Model loaded from {filepath}")


# Test function
def test_engagement_classifier():
    """Test engagement classifier with synthetic data"""
    import sys
    sys.path.append('.')
    from src.utils.utils import load_config
    
    # Load config
    config = load_config('config/config.yaml')
    
    # Initialize classifier
    classifier = EngagementClassifier(config)
    
    print("Testing with rule-based predictions (no training)...\n")
    
    # Create test scenarios
    scenarios = [
        ("Hand raised", np.array([0]*8 + [1, 0] + [0]*14)),  # Hand raised
        ("Looking down + slouching", np.array([0, 0, 1, 0, 0, 0, 0, 1] + [0]*16)),
        ("Forward lean + stable", np.array([0]*6 + [1, 0] + [0]*8 + [0.8] + [0]*7)),
        ("Phone usage", np.array([0]*14 + [1] + [0]*9)),
        ("Writing", np.array([0]*12 + [0, 1] + [0]*10)),
    ]
    
    for desc, features in scenarios:
        engagement, conf = classifier.predict(features)
        score = classifier.get_engagement_score(engagement)
        print(f"{desc:30s} → {engagement:20s} (score: {score:.2f}, conf: {conf:.2f})")


if __name__ == '__main__':
    test_engagement_classifier()
