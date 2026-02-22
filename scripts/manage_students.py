"""
Student Management Utility
View, delete, or clear student enrollment data
"""

import sys
sys.path.append('.')

from src.utils.utils import load_config
from src.identification.student_database import StudentDatabase
from pathlib import Path
import shutil


class StudentManager:
    """Manage student enrollments"""
    
    def __init__(self, config_path: str = 'config/config.yaml'):
        """Initialize student manager"""
        self.config = load_config(config_path)
        self.database = StudentDatabase(self.config)
        
    def list_students(self):
        """List all enrolled students"""
        students = self.database.get_all_students()
        
        if not students:
            print("\nNo students enrolled yet.")
            return
        
        print(f"\n{'='*60}")
        print(f"ENROLLED STUDENTS ({len(students)})")
        print(f"{'='*60}")
        
        for idx, student in enumerate(students, 1):
            print(f"\n{idx}. Student ID: {student['student_id']}")
            print(f"   Name: {student['name']}")
            print(f"   Photos: {student['num_photos']}")
            print(f"   Enrolled: {student.get('created_at', 'N/A')}")
    
    def delete_student(self, student_id: str):
        """Delete a specific student"""
        # Get student info first
        student = self.database.get_student(student_id)
        
        if not student:
            print(f"\n❌ Student ID '{student_id}' not found.")
            return False
        
        # Confirm deletion
        print(f"\n⚠️  WARNING: You are about to delete:")
        print(f"   Student ID: {student_id}")
        print(f"   Name: {student['name']}")
        print(f"   Photos: {student['num_photos']}")
        
        confirm = input("\nType 'DELETE' to confirm: ").strip()
        
        if confirm != 'DELETE':
            print("Deletion canceled.")
            return False
        
        # Delete from database
        self.database.delete_student(student_id)
        
        # Delete photo directory
        photo_dir = Path(f'data/students/{student_id}')
        if photo_dir.exists():
            shutil.rmtree(photo_dir)
            print(f"✓ Deleted photos: {photo_dir}")
        
        print(f"\n✓ Successfully deleted student: {student['name']} ({student_id})")
        return True
    
    def clear_all_students(self):
        """Delete all enrolled students"""
        students = self.database.get_all_students()
        
        if not students:
            print("\nNo students to delete.")
            return
        
        print(f"\n{'='*60}")
        print(f"⚠️  WARNING: COMPLETE DATA DELETION")
        print(f"{'='*60}")
        print(f"This will DELETE ALL enrolled students ({len(students)} total):")
        
        for student in students:
            print(f"  - {student['name']} ({student['student_id']})")
        
        print(f"\nThis will also delete:")
        print(f"  - All enrollment photos")
        print(f"  - Student database")
        print(f"  - Trained SVM model (if exists)")
        
        confirm1 = input("\nType 'DELETE ALL' to confirm: ").strip()
        
        if confirm1 != 'DELETE ALL':
            print("Deletion canceled.")
            return
        
        confirm2 = input("Are you absolutely sure? Type 'YES': ").strip()
        
        if confirm2 != 'YES':
            print("Deletion canceled.")
            return
        
        # Delete all students from database
        for student in students:
            self.database.delete_student(student['student_id'])
        
        # Delete all photo directories
        students_dir = Path('data/students')
        if students_dir.exists():
            shutil.rmtree(students_dir)
            students_dir.mkdir(parents=True, exist_ok=True)
            print(f"✓ Deleted all student photos")
        
        # Delete trained model
        model_path = Path('data/models/svm_classifier.pkl')
        if model_path.exists():
            model_path.unlink()
            print(f"✓ Deleted trained SVM model")
        
        print(f"\n✓ Successfully deleted all student data!")
        print(f"  You can now enroll new students from scratch.")


def main():
    """Main menu"""
    manager = StudentManager()
    
    while True:
        print(f"\n{'='*60}")
        print("STUDENT MANAGEMENT")
        print(f"{'='*60}")
        print("1. View all enrolled students")
        print("2. Delete specific student")
        print("3. Delete ALL students (clear database)")
        print("4. Exit")
        
        choice = input("\nSelect option (1-4): ").strip()
        
        if choice == '1':
            manager.list_students()
        
        elif choice == '2':
            manager.list_students()
            student_id = input("\nEnter student ID to delete: ").strip()
            
            if student_id:
                manager.delete_student(student_id)
                
                # Ask if they want to retrain
                remaining = manager.database.get_all_students()
                if remaining:
                    retrain = input("\nRetrain SVM model with remaining students? (y/n): ").strip().lower()
                    if retrain == 'y':
                        print("\nRun: python scripts/train_svm.py")
        
        elif choice == '3':
            manager.clear_all_students()
        
        elif choice == '4':
            print("\nGoodbye!")
            break
        
        else:
            print("Invalid option. Please select 1-4.")


if __name__ == '__main__':
    main()
