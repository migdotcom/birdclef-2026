"""
Submit a Vertex AI custom training job.

Usage:
    python scripts/vertex_submit.py \
        --project my-project \
        --bucket my-bucket \
        --fold 0 \
        --gpu t4
"""

import argparse
import subprocess
import sys


GPU_CONFIGS = {
    "t4": {
        "machine_type": "n1-standard-4",
        "accelerator_type": "NVIDIA_TESLA_T4",
        "accelerator_count": 1,
        "cost_per_hour": 0.35 + 0.19,  # T4 + n1-standard-4
    },
    "l4": {
        "machine_type": "g2-standard-4",
        "accelerator_type": "NVIDIA_L4",
        "accelerator_count": 1,
        "cost_per_hour": 0.70 + 0.19,  # L4 + g2-standard-4
    },
    "a100": {
        "machine_type": "a2-highgpu-1g",
        "accelerator_type": "NVIDIA_TESLA_A100",
        "accelerator_count": 1,
        "cost_per_hour": 3.67,  # a2-highgpu-1g (GPU included)
    },
}

# Rough training time estimates per fold (20 epochs)
EST_HOURS = {"t4": 2.0, "l4": 1.2, "a100": 0.5}


def check_gcs_data(bucket: str, path: str = "data/birdclef-2026") -> bool:
    """Verify training data exists in GCS before burning GPU hours."""
    gcs_path = f"gs://{bucket}/{path}/"
    result = subprocess.run(
        ["gsutil", "ls", gcs_path],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        return False
    # Check for the key files we need
    files = result.stdout.strip().split("\n")
    return len(files) > 0


def print_cost_estimate(gpu: str, n_folds: int):
    """Print estimated cost before submitting."""
    cfg = GPU_CONFIGS[gpu]
    hours = EST_HOURS[gpu]
    cost_per_fold = cfg["cost_per_hour"] * hours
    total_cost = cost_per_fold * n_folds
    print(f"--- Cost estimate ---")
    print(f"  GPU:            {gpu} @ ${cfg['cost_per_hour']:.2f}/hr")
    print(f"  Est. time/fold: ~{hours:.1f} hr")
    print(f"  Folds:          {n_folds}")
    print(f"  Est. total:     ~${total_cost:.2f}")
    print(f"---------------------")
    print()


def submit(project: str, bucket: str, region: str, fold: int, gpu: str,
           skip_checks: bool = False):
    try:
        from google.cloud import aiplatform
    except ImportError:
        print("Install the SDK first:  pip install google-cloud-aiplatform")
        sys.exit(1)

    gpu_cfg = GPU_CONFIGS[gpu]
    image = f"{region}-docker.pkg.dev/{project}/birdclef/trainer:latest"

    # Vertex auto-mounts GCS at /gcs/
    data_dir = f"/gcs/{bucket}/data/birdclef-2026"
    output_dir = f"/gcs/{bucket}/outputs/cnn_baseline"

    print(f"Project:  {project}")
    print(f"Image:    {image}")
    print(f"GPU:      {gpu} ({gpu_cfg['accelerator_type']})")
    print(f"Data:     gs://{bucket}/data/birdclef-2026")
    print(f"Output:   gs://{bucket}/outputs/cnn_baseline")
    print(f"Fold:     {fold}")
    print()

    # Pre-flight checks
    if not skip_checks:
        print("Pre-flight: checking GCS data...")
        if not check_gcs_data(bucket):
            print("ERROR: Training data not found in GCS.")
            print(f"  Expected: gs://{bucket}/data/birdclef-2026/")
            print(f"  Upload first: python scripts/colab_drive_to_gcs.py {bucket}")
            print(f"  Or: gsutil -m cp -r /path/to/birdclef-2026 gs://{bucket}/data/")
            sys.exit(1)
        print("  Data found.")
        print()

    print_cost_estimate(gpu, n_folds=1)

    aiplatform.init(project=project, location=region)

    job = aiplatform.CustomContainerTrainingJob(
        display_name=f"birdclef-fold{fold}-{gpu}",
        container_uri=image,
    )

    job.run(
        args=[
            "--data_dir", data_dir,
            "--output_dir", output_dir,
            "--fold", str(fold),
        ],
        machine_type=gpu_cfg["machine_type"],
        accelerator_type=gpu_cfg["accelerator_type"],
        accelerator_count=gpu_cfg["accelerator_count"],
        replica_count=1,
    )

    print(f"\nJob complete: {job.resource_name}")


def submit_all_folds(project: str, bucket: str, region: str, gpu: str,
                     skip_checks: bool = False):
    """Submit all 5 folds. They run in parallel."""
    try:
        from google.cloud import aiplatform
    except ImportError:
        print("Install the SDK first:  pip install google-cloud-aiplatform")
        sys.exit(1)

    # Pre-flight checks
    if not skip_checks:
        print("Pre-flight: checking GCS data...")
        if not check_gcs_data(bucket):
            print("ERROR: Training data not found in GCS.")
            print(f"  Expected: gs://{bucket}/data/birdclef-2026/")
            print(f"  Upload first: python scripts/colab_drive_to_gcs.py {bucket}")
            sys.exit(1)
        print("  Data found.")
        print()

    print_cost_estimate(gpu, n_folds=5)

    gpu_cfg = GPU_CONFIGS[gpu]
    image = f"{region}-docker.pkg.dev/{project}/birdclef/trainer:latest"
    data_dir = f"/gcs/{bucket}/data/birdclef-2026"
    output_dir = f"/gcs/{bucket}/outputs/cnn_baseline"

    aiplatform.init(project=project, location=region)

    jobs = []
    for fold in range(5):
        print(f"Submitting fold {fold}...")
        job = aiplatform.CustomContainerTrainingJob(
            display_name=f"birdclef-fold{fold}-{gpu}",
            container_uri=image,
        )
        job.run(
            args=[
                "--data_dir", data_dir,
                "--output_dir", output_dir,
                "--fold", str(fold),
            ],
            machine_type=gpu_cfg["machine_type"],
            accelerator_type=gpu_cfg["accelerator_type"],
            accelerator_count=gpu_cfg["accelerator_count"],
            replica_count=1,
            sync=False,  # Don't wait for completion — submit and move on
        )
        jobs.append(job)
        print(f"  Submitted: {job.resource_name}")

    print(f"\nAll 5 folds submitted. Monitor at:")
    print(f"  https://console.cloud.google.com/vertex-ai/training/custom-jobs?project={project}")

    # Machine-readable output for CI
    for job in jobs:
        print(f"JOB_RESOURCE:{job.resource_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True, help="GCP project ID")
    parser.add_argument("--bucket", required=True, help="GCS bucket name (no gs://)")
    parser.add_argument("--fold", type=int, default=0, help="Fold to train (0-4), or -1 for all")
    parser.add_argument("--gpu", default="t4", choices=["t4", "l4", "a100"])
    parser.add_argument("--region", default="us-central1")
    parser.add_argument("--skip-checks", action="store_true", help="Skip GCS pre-flight checks")
    args = parser.parse_args()

    if args.fold == -1:
        submit_all_folds(args.project, args.bucket, args.region, args.gpu,
                         skip_checks=args.skip_checks)
    else:
        submit(args.project, args.bucket, args.region, args.fold, args.gpu,
               skip_checks=args.skip_checks)
