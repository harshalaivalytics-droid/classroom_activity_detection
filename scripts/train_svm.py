"""
Train SSA-SVM Classifier
Loads enrolled student embeddings and trains the classifier
"""

import sys
sys.path.append('.')

from src.utils.utils import load_config
from src.identification.student_database import StudentDatabase
from src.identification.svm_classifier import SSASVMClassifier
import numpy as np


def main():
    """Main training function"""
    print("\n" + "="*60)
    print("SSA-SVM CLASSIFIER TRAINING")
    print("="*60)
    
    # Load config
    config = load_config('config/config.yaml')
    
    # Initialize database
    database = StudentDatabase(config)
    
    # Get database stats
    stats = database.get_stats()
    print(f"\nDatabase Statistics:")
    print(f"  Students: {stats['num_students']}")
    print(f"  Embeddings: {stats['num_embeddings']}")
    print(f"  Avg photos/student: {stats['avg_photos_per_student']:.1f}")
    
    if stats['num_students'] < 2:
        print("\nERROR: Need at least 2 students enrolled to train classifier")
        print("Please run 'python scripts/enroll_students.py' first")
        return
    
    # Load embeddings
    print("\nLoading student embeddings...")
    embeddings, labels = database.get_embeddings()
    
    print(f"  Loaded {len(embeddings)} embeddings")
    print(f"  Feature dimension: {embeddings.shape[1]}")
    print(f"  Unique students: {len(np.unique(labels))}")
    
    # Show student distribution
    unique_labels, counts = np.unique(labels, return_counts=True)
    print(f"\nStudent distribution:")
    for label, count in zip(unique_labels, counts):
        student_info = database.get_student(label)
        name = student_info['name'] if student_info else label
        print(f"  {name} ({label}): {count} photos")
    
    # Initialize classifier
    print("\n" + "="*60)
    print("Initializing SSA-SVM Classifier...")
    print("="*60)
    classifier = SSASVMClassifier(config)
    
    # Train with SSA optimization
    print("\nStarting SSA optimization...")
    print("This may take a few minutes depending on dataset size...\n")
    
    result = classifier.train(
        embeddings, 
        labels, 
        use_ssa=True,  # Use SSA optimization
        verbose=True
    )
    
    # Save model
    model_path = 'data/models/svm_classifier.pkl'
    classifier.save_model(model_path)
    
    print(f"\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"  Model saved to: {model_path}")
    print(f"  Training accuracy: {result['train_accuracy']:.4f}")
    print(f"  Best parameters: {result['best_params']}")
    print("\nYou can now run the main system:")
    print("  python scripts/run_system.py")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
