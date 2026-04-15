#!/usr/bin/env python3
"""
GrabXPU - GPU memory grabber for Kunlun P800 XPU.

Grabs XPU device memory and optionally maintains a target utilization level,
or runs a custom script once the memory is secured.

Usage:
    python grab_xpu.py <mem_gb> <hours> <device_ids> <utilization> [script.sh]

Examples:
    # Grab 16 GB on devices 0,1,2,3, hold for 24h at 50% utilization
    python grab_xpu.py 16 24 0,1,2,3 0.5

    # Grab 32 GB on device 0, then run a training script
    python grab_xpu.py 32 24 0 0.5 run.sh
"""

import argparse
import os
import signal
import subprocess
import sys
import time

import paddle


BYTES_PER_GB = 1024.0 * 1024.0 * 1024.0
POLL_INTERVAL_S = 5.0
LOG_INTERVAL_S = 10.0


def parse_device_ids(raw: str, total_devices: int) -> list[int]:
    if raw.strip() == "-1":
        return list(range(total_devices))
    ids = [int(x) for x in raw.split(",")]
    for i in ids:
        if i < 0 or i >= total_devices:
            raise ValueError(
                f"Invalid device ID {i} (system has {total_devices} XPU devices)"
            )
    return ids


def parse_args():
    parser = argparse.ArgumentParser(
        description="GrabXPU — memory grabber for Kunlun P800 XPU",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("mem_gb", type=float, help="Device memory to occupy (GB)")
    parser.add_argument("hours", type=float, help="How long to hold (hours)")
    parser.add_argument(
        "device_ids",
        type=str,
        help="Comma-separated device IDs, or -1 for all",
    )
    parser.add_argument(
        "utilization",
        type=float,
        help="Target utilization ratio (0.0, 1.0]",
    )
    parser.add_argument(
        "script",
        nargs="?",
        default=None,
        help="Optional shell script to run after grabbing memory",
    )
    return parser.parse_args()


def get_device_count() -> int:
    return paddle.device.xpu.device_count()


def allocate_on_device(dev_id: int, size_bytes: int) -> paddle.Tensor | None:
    """Try to allocate *size_bytes* of memory on the given XPU device."""
    paddle.device.set_device(f"xpu:{dev_id}")
    num_floats = size_bytes // 4
    try:
        t = paddle.zeros([num_floats], dtype="float32")
        return t
    except Exception:
        return None


def allocate_all(
    device_ids: list[int], size_bytes: int
) -> dict[int, paddle.Tensor]:
    """Retry until memory is allocated on every requested device."""
    holders: dict[int, paddle.Tensor] = {}
    attempt = 0
    while True:
        attempt += 1
        print(f"Try allocate XPU memory (attempt {attempt}) >>>>>>>>>>>>>>>>>>>>")
        all_ok = True
        for dev_id in device_ids:
            if dev_id in holders:
                continue
            t = allocate_on_device(dev_id, size_bytes)
            if t is not None:
                print(
                    f"  XPU-{dev_id}: Successfully allocated "
                    f"{size_bytes / BYTES_PER_GB:.2f} GB"
                )
                holders[dev_id] = t
            else:
                print(
                    f"  XPU-{dev_id}: Failed to allocate "
                    f"{size_bytes / BYTES_PER_GB:.2f} GB"
                )
                all_ok = False
        if all_ok:
            break
        time.sleep(POLL_INTERVAL_S)

    print("Successfully allocated memory on all XPU devices!")
    return holders


def build_workload(dev_id: int, size: int = 1024):
    """Create a pair of matrices for generating compute load."""
    paddle.device.set_device(f"xpu:{dev_id}")
    a = paddle.randn([size, size], dtype="float32")
    b = paddle.randn([size, size], dtype="float32")
    return a, b


def run_default_workload(
    device_ids: list[int],
    holders: dict[int, paddle.Tensor],
    total_hours: float,
    utilization: float,
):
    """Keep XPU busy at the target utilization by running matmul in a loop."""
    print(
        f"Running default workload with target utilization: "
        f"{utilization * 100:.0f}% >>>>>>>>>>>>>>>>>>>>"
    )

    workloads = {}
    for dev_id in device_ids:
        workloads[dev_id] = build_workload(dev_id)

    start = time.monotonic()
    last_log = start

    while True:
        t1 = time.monotonic()

        for dev_id in device_ids:
            paddle.device.set_device(f"xpu:{dev_id}")
            a, b = workloads[dev_id]
            _c = paddle.matmul(a, b)
        paddle.device.synchronize()

        t2 = time.monotonic()
        on_ms = (t2 - t1) * 1000.0

        if utilization < 1.0 and on_ms > 0:
            off_ms = on_ms * (1.0 / utilization - 1.0)
            if off_ms > 1.0:
                time.sleep(off_ms / 1000.0)

        elapsed_h = (time.monotonic() - start) / 3600.0
        if elapsed_h >= total_hours:
            break

        now = time.monotonic()
        if now - last_log >= LOG_INTERVAL_S:
            print(
                f"Occupied time: {elapsed_h:.2f} hours "
                f"(last kernel: {on_ms:.3f} ms)"
            )
            last_log = now


def run_custom_script(
    holders: dict[int, paddle.Tensor],
    device_ids: list[int],
    script_path: str,
):
    """Release grabbed memory and run the user's script."""
    print(f"Running custom script: {script_path} >>>>>>>>>>>>>>>>>>>>")
    for dev_id in list(holders.keys()):
        del holders[dev_id]

    env = os.environ.copy()
    env["XPU_VISIBLE_DEVICES"] = ",".join(str(d) for d in device_ids)
    subprocess.run(["sh", script_path], env=env, check=False)


def main():
    args = parse_args()

    if args.mem_gb <= 0:
        sys.exit("Error: memory size must be positive")
    if args.hours < 0:
        sys.exit("Error: duration must be non-negative")
    if not (0.0 < args.utilization <= 1.0):
        sys.exit("Error: utilization must be in (0.0, 1.0]")

    total_devices = get_device_count()
    if total_devices == 0:
        sys.exit("Error: no XPU devices found")

    device_ids = parse_device_ids(args.device_ids, total_devices)

    size_bytes = int(args.mem_gb * BYTES_PER_GB)

    print(f"XPU memory (GB):       {args.mem_gb:.2f}")
    print(f"Occupied time (h):     {args.hours:.2f}")
    print(f"Target utilization:    {args.utilization * 100:.0f}%")
    print(f"Device IDs:            {','.join(map(str, device_ids))}")
    if args.script:
        print(f"Script path:           {args.script}")

    holders = allocate_all(device_ids, size_bytes)

    def _cleanup(signum, frame):
        print("\nCaught signal, releasing memory...")
        for dev_id in list(holders.keys()):
            del holders[dev_id]
        sys.exit(0)

    signal.signal(signal.SIGINT, _cleanup)
    signal.signal(signal.SIGTERM, _cleanup)

    if args.script:
        run_custom_script(holders, device_ids, args.script)
    else:
        run_default_workload(device_ids, holders, args.hours, args.utilization)
        for dev_id in list(holders.keys()):
            del holders[dev_id]

    print("Done.")


if __name__ == "__main__":
    main()
