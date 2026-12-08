"""Run the prepared Kaggle dependency chain and retain small status reports locally."""

import argparse
import hashlib
import json
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


def accepted_kernel(receipt, requested):
    match = re.search(
        r"successfully pushed\.\s+Please check progress at https://www\.kaggle\.com/code/([\w-]+/[\w-]+)",
        receipt,
    )
    kernel = match.group(1) if match else requested
    if kernel.split("/", 1)[0].casefold() != requested.split("/", 1)[0].casefold():
        raise ValueError("Kaggle push receipt names a different notebook owner")
    return kernel


def bind_accepted_kernel(item, requested):
    actual = accepted_kernel(item["push_receipt"], requested)
    if actual != requested:
        item.update(requested_id=requested, id=actual, url="https://www.kaggle.com/code/" + actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kaggle", default="kaggle")
    parser.add_argument("--packages", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--single-package", help="Run one package directory beneath --packages")
    parser.add_argument("--resume-submitted", action="store_true", help="Resume monitoring an already submitted single package without pushing it")
    parser.add_argument("--once", action="store_true", help="Check an existing submission once and collect if it has finished")
    parser.add_argument("--dependency-report", type=Path, help="Wait for an existing campaign report to reach completed")
    parser.add_argument("--wait-for-gpu-slot", action="store_true", help="Retry a new single GPU job when Kaggle reports its concurrent session limit")
    args = parser.parse_args()
    if args.once and not args.resume_submitted:
        parser.error("--once requires --resume-submitted")
    if args.wait_for_gpu_slot and (not args.single_package or args.resume_submitted):
        parser.error("--wait-for-gpu-slot requires a new single-package submission")
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"state": "running", "created_at": datetime.now(timezone.utc).isoformat(), "stages": []}
    if args.resume_submitted:
        if not args.single_package or args.dependency_report:
            parser.error("--resume-submitted requires --single-package and an already submitted job")
        report = json.loads(args.report.read_text())
        package = args.packages / args.single_package
        metadata = json.loads((package / "kernel-metadata.json").read_text())
        saved = report.get("stages", [])
        if (len(saved) != 1
                or saved[0]["script_sha256"] != hashlib.sha256((package / "run.py").read_bytes()).hexdigest()
                or "successfully pushed" not in saved[0].get("push_receipt", "")):
            parser.error("Cannot match the existing submission receipt to this package")
        actual = accepted_kernel(saved[0]["push_receipt"], metadata["id"])
        if saved[0]["id"] not in (actual, metadata["id"]) or saved[0].get("requested_id", metadata["id"]) != metadata["id"]:
            parser.error("Cannot match the existing submission identity to this package")
        bind_accepted_kernel(saved[0], metadata["id"])
        if report["state"] == "completed":
            return
        report.update(state="running", resumed_at=datetime.now(timezone.utc).isoformat())
        report.pop("error", None)

    def save():
        report["checked_at"] = datetime.now(timezone.utc).isoformat()
        temporary = args.report.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(args.report)

    def call(options, timeout=120):
        result = subprocess.run([args.kaggle, *options], text=True, capture_output=True, timeout=timeout)
        if result.returncode:
            raise RuntimeError(f"Kaggle command failed: {options[:2]}\n{result.stdout}\n{result.stderr}")
        return result.stdout

    stages = [("cache-r01", False, "^archive.json$"),
              ("prepare-r01", True, "(preparation|prior-map|feature-manifest)\\.json$"),
              ("train-r01", True, None)]
    if args.single_package:
        stages = [(args.single_package, True, None)]
    try:
        if args.dependency_report:
            report.update(state="waiting_dependency", dependency_report=str(args.dependency_report))
            save()
            print(json.dumps({"state": "waiting_dependency", "report": str(args.dependency_report)}), flush=True)
            while True:
                dependency = json.loads(args.dependency_report.read_text())
                if dependency["state"] == "completed":
                    break
                if dependency["state"] == "failed":
                    raise RuntimeError("Required earlier campaign failed; dependent training was not launched")
                time.sleep(45)
            report["dependency_sha256"] = hashlib.sha256(args.dependency_report.read_bytes()).hexdigest()
            report["state"] = "running"
            save()
        for folder, push, pattern in stages:
            package = args.packages / folder
            metadata = json.loads((package / "kernel-metadata.json").read_text())
            if not metadata["is_private"]:
                raise ValueError("Campaign packages must be private")
            item = {"id": metadata["id"], "script_sha256": hashlib.sha256((package / "run.py").read_bytes()).hexdigest(),
                    "status": "prepared", "url": "https://www.kaggle.com/code/" + metadata["id"]}
            if args.resume_submitted:
                item = report["stages"][0]
                push = False
            else:
                report["stages"].append(item)
            save()
            if push:
                command = ["kernels", "push", "-p", str(package), "--timeout", "43200"]
                if metadata["enable_gpu"]:
                    command += ["--accelerator", "NvidiaTeslaT4"]
                while True:
                    receipt = call(command)
                    if "successfully pushed" in receipt:
                        item.update(push_receipt=receipt, submitted_at=datetime.now(timezone.utc).isoformat())
                        bind_accepted_kernel(item, metadata["id"])
                        item.pop("last_push_rejection", None)
                        report["state"] = "running"
                        break
                    item["last_push_rejection"] = receipt.strip()
                    session_limit = re.search(r"Maximum batch GPU session count of \d+ reached", receipt)
                    if not (metadata["enable_gpu"] and args.wait_for_gpu_slot and session_limit):
                        raise RuntimeError(f"Kaggle did not accept the push: {receipt.strip()}")
                    if report["state"] != "waiting_gpu_slot":
                        print(json.dumps({"id": item["id"], "state": "waiting_gpu_slot", "reason": session_limit.group()}), flush=True)
                    report.update(state="waiting_gpu_slot")
                    save()
                    time.sleep(60)
                save()
                print(json.dumps({"id": item["id"], "state": "submitted"}), flush=True)
            failures = 0
            while True:
                try:
                    status_text = call(["kernels", "status", item["id"]])
                    match = re.search(r'KernelWorkerStatus\.([A-Z_]+)', status_text)
                    if not match:
                        raise RuntimeError(f"Unrecognized Kaggle status: {status_text}")
                    status = match.group(1)
                    failures = 0
                except (RuntimeError, subprocess.TimeoutExpired) as error:
                    failures += 1
                    item["status"] = "unknown"
                    item["status_error"] = str(error)
                    save()
                    if failures >= 5:
                        raise
                    time.sleep(30)
                    continue
                changed = status != item["status"]
                item.update(status=status, verified_at=datetime.now(timezone.utc).isoformat())
                item.pop("status_error", None)
                save()
                if changed:
                    print(json.dumps({"id": item["id"], "status": status}), flush=True)
                if status in ("COMPLETE", "ERROR", "CANCELLED", "CANCELED"):
                    destination = args.output / folder
                    command = ["kernels", "output", item["id"], "-p", str(destination), "--page-size", "200"]
                    if pattern:
                        command += ["--file-pattern", pattern]
                    item["download_receipt"] = call(command, timeout=1800)
                    item["local_output"] = str(destination)
                    save()
                    if status != "COMPLETE":
                        raise RuntimeError(f"Kaggle stage ended with {status}: {item['id']}")
                    break
                if args.once:
                    return
                time.sleep(45)
        report["state"] = "completed"
        save()
        print(json.dumps({"state": "completed", "report": str(args.report)}), flush=True)
    except Exception as error:
        report.update(state="failed", error=str(error))
        save()
        print(json.dumps({"state": "failed", "error": str(error)}), flush=True)
        raise


if __name__ == "__main__":
    main()
