#!/usr/bin/env python3
"""Show how CUDA logical device IDs map to nvidia-smi physical GPU IDs."""

import csv
import io
import os
import subprocess

import torch


def query_physical_gpus():
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,pci.bus_id,name,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    rows = {}
    for row in csv.reader(io.StringIO(output), skipinitialspace=True):
        index, uuid, bus_id, name, memory_used, memory_free = row
        rows[uuid] = {
            "index": index,
            "bus_id": bus_id,
            "name": name,
            "memory_used": memory_used,
            "memory_free": memory_free,
        }
    return rows


def main():
    physical_gpus = query_physical_gpus()
    print(f"CUDA_DEVICE_ORDER={os.getenv('CUDA_DEVICE_ORDER')!r}")
    print(f"CUDA_VISIBLE_DEVICES={os.getenv('CUDA_VISIBLE_DEVICES')!r}")
    print(f"torch={torch.__version__}, torch CUDA={torch.version.cuda}")
    print(f"visible logical device count={torch.cuda.device_count()}")

    for logical_index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(logical_index)
        uuid = str(getattr(properties, "uuid", None))
        physical = physical_gpus.get(uuid) or physical_gpus.get(f"GPU-{uuid}")
        if physical is None:
            print(
                f"logical cuda:{logical_index} -> {properties.name}, "
                f"UUID={uuid} (physical index unavailable)"
            )
            continue
        print(
            f"logical cuda:{logical_index} -> nvidia-smi GPU {physical['index']} "
            f"| {physical['name']} | bus {physical['bus_id']} | UUID {uuid} "
            f"| used/free {physical['memory_used']}/{physical['memory_free']} MiB"
        )


if __name__ == "__main__":
    main()
