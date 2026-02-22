"""
Student Database Management System
Handles student enrollment, feature storage, and retrieval
Includes AES-256 encryption for privacy
"""

import sqlite3
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import json
from datetime import datetime
import logging
from cryptography.fernet import Fernet


class StudentDatabase:
    """
    Database for managing student information and embeddings
    Features encrypted storage for privacy
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize student database
        
        Args:
            config: Configuration dictionary
        """
        self.config = config.get('database', {})
        self.db_path = self.config.get('path', 'data/database/students.db')
        
        # Initialize logger first
        self.logger = logging.getLogger('StudentDatabase')
        
        # Encryption
        self.encrypt_embeddings = config['identification'].get('encrypt_embeddings', True)
        self.encryption_key_file = config['identification'].get('encryption_key_file', 
                                                                'config/encryption.key')
        self.cipher = self._initialize_encryption()
        
        # Create database
        self._create_database()
    
    def _initialize_encryption(self):
        """Initialize encryption for embeddings"""
        if not self.encrypt_embeddings:
            return None
        
        key_path = Path(self.encryption_key_file)
        
        if key_path.exists():
            with open(key_path, 'rb') as f:
                key = f.read()
        else:
            key = Fernet.generate_key()
            key_path.parent.mkdir(parents=True, exist_ok=True)
            with open(key_path, 'wb') as f:
                f.write(key)
            self.logger.info(f"Generated encryption key: {key_path}")
        
        return Fernet(key)
    
    def _create_database(self):
        """Create database tables if they don't exist"""
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Students table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS students (
                student_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                enrollment_date TEXT NOT NULL,
                num_photos INTEGER DEFAULT 0,
                metadata TEXT
            )
        ''')
        
        # Embeddings table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                embedding BLOB NOT NULL,
                photo_path TEXT,
                created_date TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(student_id)
            )
        ''')
        
        # Session logs table (for analytics)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS session_logs (
                session_id TEXT PRIMARY KEY,
                start_time TEXT NOT NULL,
                end_time TEXT,
                num_students INTEGER,
                metadata TEXT
            )
        ''')
        
        conn.commit()
        conn.close()
        
        self.logger.info(f"Database initialized: {self.db_path}")
    
    def add_student(self, student_id: str, name: str, metadata: Dict[str, Any] = None) -> bool:
        """
        Add a new student to database
        
        Args:
            student_id: Unique student ID
            name: Student name
            metadata: Additional metadata (dict)
        
        Returns:
            True if successful
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                INSERT INTO students (student_id, name, enrollment_date, metadata)
                VALUES (?, ?, ?, ?)
            ''', (student_id, name, datetime.now().isoformat(), 
                  json.dumps(metadata) if metadata else None))
            
            conn.commit()
            self.logger.info(f"Added student: {student_id} ({name})")
            return True
            
        except sqlite3.IntegrityError:
            self.logger.warning(f"Student {student_id} already exists")
            return False
            
        finally:
            conn.close()
    
    def add_embedding(self, student_id: str, embedding: np.ndarray, 
                     photo_path: str = None) -> bool:
        """
        Add feature embedding for a student
        
        Args:
            student_id: Student ID
            embedding: Feature vector
            photo_path: Path to source photo
        
        Returns:
            True if successful
        """
        # Encrypt embedding if enabled
        embedding_bytes = embedding.tobytes()
        if self.cipher:
            embedding_bytes = self.cipher.encrypt(embedding_bytes)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                INSERT INTO embeddings (student_id, embedding, photo_path, created_date)
                VALUES (?, ?, ?, ?)
            ''', (student_id, embedding_bytes, photo_path, datetime.now().isoformat()))
            
            # Update student photo count
            cursor.execute('''
                UPDATE students 
                SET num_photos = (SELECT COUNT(*) FROM embeddings WHERE student_id = ?)
                WHERE student_id = ?
            ''', (student_id, student_id))
            
            conn.commit()
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to add embedding: {e}")
            return False
            
        finally:
            conn.close()
    
    def get_student(self, student_id: str) -> Optional[Dict[str, Any]]:
        """Get student information"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM students WHERE student_id = ?', (student_id,))
        row = cursor.fetchone()
        conn.close()
        
        if row:
            return {
                'student_id': row[0],
                'name': row[1],
                'enrollment_date': row[2],
                'num_photos': row[3],
                'metadata': json.loads(row[4]) if row[4] else {}
            }
        return None
    
    def get_all_students(self) -> List[Dict[str, Any]]:
        """Get all students"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM students')
        rows = cursor.fetchall()
        conn.close()
        
        students = []
        for row in rows:
            students.append({
                'student_id': row[0],
                'name': row[1],
                'enrollment_date': row[2],
                'num_photos': row[3],
                'metadata': json.loads(row[4]) if row[4] else {}
            })
        
        return students
    
    def get_embeddings(self, student_id: str = None) -> Tuple[np.ndarray, List[str]]:
        """
        Get embeddings for student(s)
        
        Args:
            student_id: Student ID (None for all students)
        
        Returns:
            (embeddings array, labels list)
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        if student_id:
            cursor.execute('SELECT embedding, student_id FROM embeddings WHERE student_id = ?', 
                          (student_id,))
        else:
            cursor.execute('SELECT embedding, student_id FROM embeddings')
        
        rows = cursor.fetchall()
        conn.close()
        
        if not rows:
            return np.array([]), []
        
        embeddings = []
        labels = []
        
        for row in rows:
            embedding_bytes = row[0]
            
            # Decrypt if needed
            if self.cipher:
                embedding_bytes = self.cipher.decrypt(embedding_bytes)
            
            # Convert back to numpy array
            embedding = np.frombuffer(embedding_bytes, dtype=np.float32)
            embeddings.append(embedding)
            labels.append(row[1])
        
        return np.array(embeddings), labels
    
    def delete_student(self, student_id: str) -> bool:
        """Delete student and all embeddings"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute('DELETE FROM embeddings WHERE student_id = ?', (student_id,))
            cursor.execute('DELETE FROM students WHERE student_id = ?', (student_id,))
            conn.commit()
            self.logger.info(f"Deleted student: {student_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to delete student: {e}")
            return False
            
        finally:
            conn.close()
    
    def log_session(self, session_id: str, num_students: int, metadata: Dict[str, Any] = None):
        """Log a monitoring session"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO session_logs (session_id, start_time, num_students, metadata)
            VALUES (?, ?, ?, ?)
        ''', (session_id, datetime.now().isoformat(), num_students,
              json.dumps(metadata) if metadata else None))
        
        conn.commit()
        conn.close()
    
    def get_stats(self) -> Dict[str, Any]:
        """Get database statistics"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT COUNT(*) FROM students')
        num_students = cursor.fetchone()[0]
        
        cursor.execute('SELECT COUNT(*) FROM embeddings')
        num_embeddings = cursor.fetchone()[0]
        
        cursor.execute('SELECT COUNT(*) FROM session_logs')
        num_sessions = cursor.fetchone()[0]
        
        conn.close()
        
        return {
            'num_students': num_students,
            'num_embeddings': num_embeddings,
            'num_sessions': num_sessions,
            'avg_photos_per_student': num_embeddings / num_students if num_students > 0 else 0
        }


# Test function
def test_database():
    """Test student database"""
    import sys
    sys.path.append('.')
    from src.utils.utils import load_config
    
    config = load_config('config/config.yaml')
    
    # Initialize database
    db = StudentDatabase(config)
    print("Database initialized")
    
    # Add test students
    db.add_student('student001', 'Alice', {'grade': 10, 'section': 'A'})
    db.add_student('student002', 'Bob', {'grade': 10, 'section': 'B'})
    
    # Add fake embeddings
    for student_id in ['student001', 'student002']:
        for i in range(3):
            fake_embedding = np.random.randn(1280).astype(np.float32)
            db.add_embedding(student_id, fake_embedding, f'photo_{i}.jpg')
    
    # Get stats
    stats = db.get_stats()
    print(f"\nDatabase stats: {stats}")
    
    # Get all students
    students = db.get_all_students()
    print(f"\nStudents:")
    for student in students:
        print(f"  {student['student_id']}: {student['name']} ({student['num_photos']} photos)")
    
    # Get embeddings
    embeddings, labels = db.get_embeddings()
    print(f"\nTotal embeddings: {len(embeddings)}, shape: {embeddings.shape}")


if __name__ == '__main__':
    test_database()
