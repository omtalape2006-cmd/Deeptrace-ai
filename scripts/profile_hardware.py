"""Print a JSON hardware and PyTorch compatibility report for this checkout."""

import json
import os
from pathlib import Path
import platform
import shutil
import subprocess

import torch
import torchvision


def main():
    cpu = json.loads(subprocess.check_output(["lscpu", "--json"], text=True))
    cpu_fields = {item["field"].rstrip(":"): item["data"] for item in cpu["lscpu"]}
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        field, value = line.split(":", 1)
        if field in {"MemTotal", "MemAvailable"}:
            mem[field] = int(value.split()[0]) * 1024
    report = {
        "os": platform.freedesktop_os_release()["PRETTY_NAME"],
        "python": platform.python_version(),
        "cpu_model": cpu_fields["Model name"],
        "physical_cores": int(cpu_fields["Core(s) per socket"])
        * int(cpu_fields["Socket(s)"]),
        "available_logical_cpus": len(os.sched_getaffinity(0)),
        "memory_bytes": mem,
        "disk_free_bytes": shutil.disk_usage(Path.cwd()).free,
        "torch": str(torch.__version__),
        "torchvision": torchvision.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_devices": [
            {"name": device.name, "vram_bytes": device.total_memory}
            for device in (
                torch.cuda.get_device_properties(i)
                for i in range(torch.cuda.device_count())
            )
        ],
    }
    if shutil.which("lspci"):
        devices = subprocess.check_output(["lspci"], text=True)
        report["display_adapters"] = [
            line
            for line in devices.splitlines()
            if any(
                kind in line for kind in ("VGA", "3D controller", "Display controller")
            )
        ]
    weights = torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1
    cached = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
    report["imagenet_weights_cached"] = cached.is_file()
    torch.set_num_threads(2)
    with torch.inference_mode():
        model = torchvision.models.efficientnet_b0(
            weights=weights if cached.is_file() else None
        )
        report["cpu_forward_shape"] = list(
            model.eval()(torch.zeros(1, 3, 224, 224)).shape
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
