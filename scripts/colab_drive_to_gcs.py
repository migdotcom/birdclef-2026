"""
Run this in a Colab cell to copy data from Google Drive to GCS.

Steps in Colab:
    1. Mount drive (already done if you ran the training notebook)
    2. Authenticate GCS:
        from google.colab import auth
        auth.authenticate_user()
    3. Run this script:
        !python scripts/colab_drive_to_gcs.py YOUR_BUCKET_NAME
"""

import subprocess
import sys

BUCKET = sys.argv[1] if len(sys.argv) > 1 else None
if not BUCKET:
    print("Usage: python colab_drive_to_gcs.py BUCKET_NAME")
    sys.exit(1)

DRIVE_DATA = "/content/drive/MyDrive/birdclef2026/data/birdclef-2026"
GCS_DATA = f"gs://{BUCKET}/data/birdclef-2026"

print(f"Copying {DRIVE_DATA} -> {GCS_DATA}")
print("This will take a while for the audio files...")
print()

# Create bucket if needed
subprocess.run(["gsutil", "mb", "-l", "us-central1", f"gs://{BUCKET}"],
               capture_output=True)

# Parallel upload
subprocess.run([
    "gsutil", "-m", "cp", "-r", DRIVE_DATA, f"gs://{BUCKET}/data/"
], check=True)

print(f"\nDone. Data at: {GCS_DATA}")
subprocess.run(["gsutil", "du", "-s", GCS_DATA])
