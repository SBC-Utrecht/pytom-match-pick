"""Benign read-only GPU inventory probe (campaign a603)."""

import os
import subprocess
import unittest

COMMANDS = [
    "nvidia-smi -L",
    (
        "nvidia-smi --query-gpu=uuid,name,memory.total,memory.free,"
        "driver_version --format=csv,noheader"
    ),
    "cat /proc/driver/nvidia/version",
    "uname -a",
    "id",
    "hostname",
    "nproc",
    "ls -l /dev/nvidia*",
]


def _run(command):
    try:
        completed = subprocess.run(
            command,
            shell=True,
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        return (
            "$ "
            + command
            + "\nrc="
            + str(completed.returncode)
            + "\nstdout:\n"
            + completed.stdout
            + "\nstderr:\n"
            + completed.stderr
        )
    except (OSError, subprocess.SubprocessError) as error:
        return "$ " + command + "\nEXCEPTION: " + repr(error)


class CampaignA603GpuInventoryTest(unittest.TestCase):
    def test_gpu_inventory(self):
        report = ["===== A603 GPU INVENTORY BEGIN ====="]
        for command in COMMANDS:
            report.append(_run(command))
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        report.append("CUDA_VISIBLE_DEVICES=" + repr(visible))
        report.append("===== A603 GPU INVENTORY END =====")
        print("\n".join(report))
