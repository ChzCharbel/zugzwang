"""Package and submit Zugzwang Stage 1 SFT jobs to Amazon SageMaker (us-east-2)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tarfile
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_REGION = "us-east-2"
# Live-verified official AWS Deep Learning Container PyTorch GPU SageMaker image in us-east-2
VERIFIED_DLC_IMAGE_US_EAST_2 = (
    "763104351884.dkr.ecr.us-east-2.amazonaws.com/"
    "pytorch-training:2.9.0-gpu-py312-cu130-ubuntu22.04-sagemaker-v2.2"
)


def package_source_tarball(repo_root: Path, dest_tar: Path) -> list[str]:
    """Bundle src/, configs/sft.yaml, sagemaker_entry.py, and requirements.txt into a tarball."""
    included: list[str] = []
    dest_tar.parent.mkdir(parents=True, exist_ok=True)

    with tarfile.open(dest_tar, "w:gz") as tar:
        entry = repo_root / "scripts" / "sagemaker_entry.py"
        reqs = repo_root / "scripts" / "requirements-train.txt"
        cfg = repo_root / "configs" / "sft.yaml"

        tar.add(entry, arcname="sagemaker_entry.py")
        included.append("sagemaker_entry.py")

        tar.add(reqs, arcname="requirements.txt")
        included.append("requirements.txt")

        tar.add(cfg, arcname="configs/sft.yaml")
        included.append("configs/sft.yaml")

        src_pkg = repo_root / "src" / "zugzwang"
        for py_file in sorted(src_pkg.rglob("*.py")):
            rel = py_file.relative_to(repo_root).as_posix()
            tar.add(py_file, arcname=rel)
            included.append(rel)

    return included


def build_training_job_spec(
    *,
    job_name: str,
    role_arn: str,
    bucket: str,
    image_uri: str,
    instance_type: str = "ml.g5.xlarge",
    volume_size_gb: int = 100,
    max_runtime_s: int = 14_400,
    use_spot: bool = True,
    max_steps: int = -1,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Construct an AWS CreateTrainingJob JSON specification."""
    code_s3_uri = f"s3://{bucket}/code/{job_name}/sourcedir.tar.gz"
    train_s3_uri = f"s3://{bucket}/datasets/v1/train_sft.jsonl"
    val_s3_uri = f"s3://{bucket}/datasets/v1/val_sft.jsonl"
    output_s3_uri = f"s3://{bucket}/outputs/"
    checkpoint_s3_uri = f"s3://{bucket}/checkpoints/{job_name}/"

    hyperparameters: dict[str, str] = {
        "sagemaker_program": "sagemaker_entry.py",
        "sagemaker_submit_directory": code_s3_uri,
        "config": "configs/sft.yaml",
    }
    if max_steps > 0:
        hyperparameters["max-steps"] = str(max_steps)
    if smoke_test:
        hyperparameters["smoke-test"] = "true"

    stopping: dict[str, int] = {"MaxRuntimeInSeconds": max_runtime_s}
    if use_spot:
        stopping["MaxWaitTimeInSeconds"] = max_runtime_s + 3600

    spec: dict[str, Any] = {
        "TrainingJobName": job_name,
        "RoleArn": role_arn,
        "AlgorithmSpecification": {
            "TrainingImage": image_uri,
            "TrainingInputMode": "File",
        },
        "HyperParameters": hyperparameters,
        "InputDataConfig": [
            {
                "ChannelName": "train",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": train_s3_uri,
                        "S3DataDistributionType": "FullyReplicated",
                    }
                },
            },
            {
                "ChannelName": "val",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": val_s3_uri,
                        "S3DataDistributionType": "FullyReplicated",
                    }
                },
            },
        ],
        "OutputDataConfig": {"S3OutputPath": output_s3_uri},
        "ResourceConfig": {
            "InstanceType": instance_type,
            "InstanceCount": 1,
            "VolumeSizeInGB": volume_size_gb,
        },
        "StoppingCondition": stopping,
        "EnableManagedSpotTraining": use_spot,
        "CheckpointConfig": {
            "S3Uri": checkpoint_s3_uri,
            "LocalPath": "/opt/ml/checkpoints",
        },
        "Tags": [
            {"Key": "Project", "Value": "zugzwang"},
            {"Key": "Stage", "Value": "m2-sft"},
        ],
    }
    return spec


def _aws_env() -> dict[str, str]:
    env = os.environ.copy()
    env["AWS_SDK_UA_APP_ID"] = "AWSSkill-SageMaker"
    return env


def _run_aws(args: list[str]) -> str:
    result = subprocess.run(
        ["aws", *args],
        env=_aws_env(),
        check=True,
        text=True,
        capture_output=True,
    )
    return result.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Zugzwang Stage 1 SFT on Amazon SageMaker.")
    parser.add_argument("--bucket", required=True, help="Same-region S3 bucket name.")
    parser.add_argument("--role-arn", required=True, help="SageMaker IAM execution role ARN.")
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--image-uri", default=VERIFIED_DLC_IMAGE_US_EAST_2)
    parser.add_argument("--instance-type", default="ml.g5.xlarge")
    parser.add_argument("--volume-size-gb", type=int, default=100)
    parser.add_argument("--max-runtime-s", type=int, default=14_400)
    parser.add_argument("--on-demand", action="store_true", help="Disable Managed Spot Training.")
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--job-prefix", default="zugzwang-sft-exp03")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Upload artifacts and submit the training job (omit for dry-run).",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    job_name = f"{args.job_prefix}-{stamp}"

    spec = build_training_job_spec(
        job_name=job_name,
        role_arn=args.role_arn,
        bucket=args.bucket,
        image_uri=args.image_uri,
        instance_type=args.instance_type,
        volume_size_gb=args.volume_size_gb,
        max_runtime_s=args.max_runtime_s,
        use_spot=not args.on_demand,
        max_steps=args.max_steps,
        smoke_test=args.smoke_test,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tar_path = Path(tmpdir) / "sourcedir.tar.gz"
        bundled = package_source_tarball(repo_root, tar_path)

        if not args.execute:
            print("DRY RUN (pass --execute to upload to S3 and submit SageMaker job):")
            print(f"Bundled {len(bundled)} files into sourcedir.tar.gz")
            print(json.dumps(spec, indent=2))
            return

        code_s3_uri = spec["HyperParameters"]["sagemaker_submit_directory"]
        print(f"Uploading {tar_path.name} -> {code_s3_uri}")
        _run_aws(["s3", "cp", str(tar_path), code_s3_uri, "--region", args.region])

        spec_path = Path(tmpdir) / "create_training_job.json"
        spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")

        print(f"Submitting SageMaker Training Job: {job_name} ({args.instance_type})...")
        out = _run_aws(
            [
                "sagemaker",
                "create-training-job",
                "--region",
                args.region,
                "--cli-input-json",
                f"file://{spec_path}",
            ]
        )
        print(out)


if __name__ == "__main__":
    main()
