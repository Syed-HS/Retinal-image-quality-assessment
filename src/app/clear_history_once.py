import sqlite3
import shutil
from pathlib import Path

# Use the same folder as your main application.
BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "assessment_history.db"
IMAGE_DIR = BASE_DIR / "assessment_images"

if not DB_PATH.exists():
    print("Assessment database does not exist.")
else:
    # Create a backup before deleting anything.
    backup_path = BASE_DIR / "assessment_history_backup.db"
    shutil.copy2(DB_PATH, backup_path)

    with sqlite3.connect(str(DB_PATH)) as conn:

        # Clear assessment records.
        conn.execute("DELETE FROM assessment_visits")

        # Reset Visit ID numbering.
        conn.execute("DELETE FROM sqlite_sequence " "WHERE name = 'assessment_visits'")

        conn.commit()

    # Remove saved original assessment images.
    if IMAGE_DIR.exists():
        for image_file in IMAGE_DIR.iterdir():
            if image_file.is_file():
                image_file.unlink()

    print("Assessment history cleared successfully.")
    print("Visit IDs will restart from 1.")
    print(f"Database backup: {backup_path}")
