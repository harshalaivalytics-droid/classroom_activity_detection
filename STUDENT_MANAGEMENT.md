# Student Data Management Guide

## How to Remove Enrolled Student Data

You have **3 options** to manage student enrollments:

---

## Option 1: Use Management Script (RECOMMENDED) ✅

Run the interactive management script:

```bash
python scripts/manage_students.py
```

### Features:
1. **View all students** - See list of enrolled students
2. **Delete specific student** - Remove one student by ID
3. **Delete ALL students** - Clear entire database
4. **Safe confirmations** - Requires typing 'DELETE' or 'DELETE ALL'

### Example Session:
```
1. View all enrolled students
2. Delete specific student
3. Delete ALL students (clear database)
4. Exit

Select option: 2

Enter student ID to delete: Harshal

⚠️  WARNING: You are about to delete:
   Student ID: Harshal
   Name: exit
   Photos: 5

Type 'DELETE' to confirm: DELETE

✓ Successfully deleted student: exit (Harshal)
```

---

## Option 2: Manual File Deletion

If you want to **completely reset** everything:

### Windows PowerShell:
```powershell
# Delete all student data
Remove-Item -Recurse -Force data/students/*
Remove-Item -Force data/database/students.db
Remove-Item -Force data/models/svm_classifier.pkl
```

### What gets deleted:
- `data/students/` - All enrollment photos
- `data/database/students.db` - Student database
- `data/models/svm_classifier.pkl` - Trained model

---

## Option 3: Selective Manual Deletion

To remove **one specific student** manually:

1. **Find student ID** - Check `data/students/` folder
2. **Delete photo folder**: `data/students/{student_id}/`
3. **Remove from database** - Use management script option 2

---

## After Deletion

### If you deleted ONE student:
You need to **retrain the model**:
```bash
python scripts/train_svm.py
```

### If you deleted ALL students:
You can start fresh:
```bash
# 1. Enroll new students
python scripts/enroll_students.py

# 2. Train the model
python scripts/train_svm.py

# 3. Run the system
python scripts/run_system.py
```

---

## What Data is Stored?

| Location | Contents | Encrypted? |
|----------|----------|------------|
| `data/students/{id}/` | Enrollment photos (JPG) | ❌ No |
| `data/database/students.db` | Student info + embeddings | ✅ Yes (embeddings) |
| `data/models/svm_classifier.pkl` | Trained SVM model | ✅ Yes |
| `config/encryption.key` | AES-256 encryption key | - |

---

## Privacy Note

All face embeddings are **encrypted with AES-256** before storage. Even if someone accesses the database, they cannot read the embeddings without the encryption key.

To completely remove all traces:
```powershell
Remove-Item -Recurse -Force data/
Remove-Item -Force config/encryption.key
```

Then restart enrollment from scratch!
