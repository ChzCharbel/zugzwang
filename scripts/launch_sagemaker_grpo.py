"""Package and submit Zugzwang Stage 2B Online Stockfish GRPO jobs to Amazon SageMaker."""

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

from launch_sagemaker_sft import DEFAULT_REGION, VERIFIED_DLC_IMAGE_US_EAST_2


def package_grpo_source_tarball(repo_root: Path, dest_tar: Path) -> list[str]:
    """Bundle src/, configs/grpo.yaml, sagemaker_grpo_entry.py, and requirements.txt."""
    included: list[str] = []
    dest_tar.parent.mkdir(parents=True, exist_ok=True)

    with tarfile.open(dest_tar, "w:gz") as tar:
        entry = repo_root / "scripts" / "sagemaker_grpo_entry.py"
        reqs = repo_root / "scripts" / "requirements-train.txt"
        cfg = repo_root / "configs" / "grpo.yaml"

        tar.add(entry, arcname="sagemaker_grpo_entry.py")
        included.append("sagemaker_grpo_entry.py")

        tar.add(reqs, arcname="requirements.txt")
        included.append("requirements.txt")

        tar.add(cfg, arcname="configs/grpo.yaml")
        included.append("configs/grpo.yaml")

        src_pkg = repo_root / "src" / "zugzwang"
        for py_file in sorted(src_pkg.rglob("*.py")):
            rel = py_file.relative_to(repo_root).as_posix()
            tar.add(py_file, arcname=rel)
            included.append(rel)

    return included


def build_grpo_training_job_spec(
    *,
    job_name: str,
    role_arn: str,
    bucket: str,
    base_model_s3_uri: str,
    image_uri: str,
    instance_type: str = "ml.g5.xlarge",
    volume_size_gb: int = 100,
    max_runtime_s: int = 18_000,
    use_spot: bool = True,
    max_steps: int = -1,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Construct an AWS CreateTrainingJob JSON payload for Stage 2B Online GRPO."""
    code_s3_uri = f"s3://{bucket}/code/{job_name}/sourcedir.tar.gz"
    train_s3_uri = f"s3://{bucket}/datasets/v3-grpo/train.jsonl"
    val_s3_uri = f"s3://{bucket}/datasets/v3-grpo/val.jsonl"
    output_s3_uri = f"s3://{bucket}/outputs/"
    checkpoint_s3_uri = f"s3://{bucket}/checkpoints/{job_name}/"

    hyperparameters: dict[str, str] = {
        "sagemaker_program": "sagemaker_grpo_entry.py",
        "sagemaker_submit_directory": code_s3_uri,
        "config": "configs/grpo.yaml",
    }
    if max_steps > 0:
        hyperparameters["max-steps"] = str(max_steps)
    if smoke_test:
        hyperparameters["smoke-test"] = "true"

    stopping: dict[str, int] = {"MaxRuntimeInSeconds": max_runtime_s}
    if use_spot:
        stopping["MaxWaitTimeInSeconds"] = max_runtime_s + 3600

    return {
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
            {
                "ChannelName": "base_model",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": base_model_s3_uri,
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
            {"Key": "Stage", "Value": "m3-grpo"},
        ],
    }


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
    parser = argparse.ArgumentParser(description="Launch Zugzwang Stage 2B GRPO on SageMaker.")
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--role-arn", required=True)
    parser.add_argument(
        "--base-model-s3-uri",
        required=True,
        help="S3 URI to Stage 1 SFT champion model.tar.gz or merged/ prefix.",
    )
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--image-uri", default=VERIFIED_DLC_IMAGE_US_EAST_2)
    parser.add_argument("--instance-type", default="ml.g5.xlarge")
    parser.add_argument("--volume-size-gb", type=int, default=100)
    parser.add_argument("--max-runtime-s", type=int, default=18_000)
    parser.add_argument("--on-demand", action="store_true")
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--job-prefix", default="zugzwang-grpo-exp05")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    job_name = f"{args.job_prefix}-{stamp}"

    spec = build_grpo_training_job_spec(
        job_name=job_name,
        role_arn=args.role_arn,
        bucket=args.bucket,
        base_model_s3_uri=args.base_model_s3_uri,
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
        bundled = package_grpo_source_tarball(repo_root, tar_path)

        if not args.execute:
            print("DRY RUN (pass --execute to upload to S3 and submit SageMaker GRPO job):")
            print(f"Bundled {len(bundled)} files into sourcedir.tar.gz")
            print(json.dumps(spec, indent=2))
            return

        code_s3_uri = spec["HyperParameters"]["sagemaker_submit_directory"]
        print(f"Uploading {tar_path.name} -> {code_s3_uri}")
        _run_aws(["s3", "cp", str(tar_path), code_s3_uri, "--region", args.region])

        spec_path = Path(tmpdir) / "create_grpo_job.json"
        spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")

        print(f"Submitting SageMaker GRPO Job: {job_name} ({args.instance_type})...")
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
