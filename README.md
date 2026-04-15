# GrabXPU

A GPU memory grabber for **Kunlun P800 XPU** — the Kunlun equivalent of [GrabGPU](https://github.com/godweiyang/GrabGPU).

Grabs XPU device memory and holds it for a specified duration, optionally maintaining a target device utilization or running a custom script once the devices are secured.

Two implementations are provided:

| File | Language | Requirements |
|---|---|---|
| `grab_xpu.py` | Python | PaddlePaddle XPU (`paddlepaddle-xpu`) |
| `gg.cpp` | C++ | XRE SDK (`xpu/runtime.h`, `libxpurt`) |

## Python version (recommended)

### Prerequisites

Run inside the official P800 Docker image:

```bash
docker pull ccr-2vdh3abv-pub.cnc.bj.baidubce.com/paddlepaddle/paddleqa:xpu-ubuntu2204-x86_64-gcc123-py310

docker run -it --name grab-xpu \
  --shm-size=128G --network=host --privileged \
  -v $(pwd):/work -w /work \
  ccr-2vdh3abv-pub.cnc.bj.baidubce.com/paddlepaddle/paddleqa:xpu-ubuntu2204-x86_64-gcc123-py310 \
  /bin/bash
```

Then install PaddlePaddle XPU:

```bash
pip install --pre paddlepaddle-xpu \
  -i https://www.paddlepaddle.org.cn/packages/nightly/xpu-p800/
```

### Usage

```
python grab_xpu.py <mem_gb> <hours> <device_ids> <utilization> [script.sh]
```

| Argument | Description |
|---|---|
| `mem_gb` | Device memory to occupy (GB) |
| `hours` | How long to hold the memory (hours) |
| `device_ids` | Comma-separated device IDs, or `-1` for all |
| `utilization` | Target utilization ratio in `(0.0, 1.0]` |
| `script.sh` | *(optional)* Custom script to run after grabbing memory |

### Examples

Grab 16 GB on devices 0–3 for 24 hours at 50% utilization:

```bash
python grab_xpu.py 16 24 0,1,2,3 0.5
```

Grab 32 GB on all devices and run a training script:

```bash
python grab_xpu.py 32 24 -1 0.5 train.sh
```

## C++ version

### Build

Requires the Kunlun XRE SDK (available inside the official Docker image).

```bash
make
```

If the SDK is installed in a non-standard path:

```bash
make XPU_SDK_ROOT=/path/to/xre-sdk
```

### Usage

```
./gg <mem_gb> <hours> <device_ids> <utilization> [script.sh]
```

Arguments are identical to the Python version.

### Examples

```bash
./gg 16 24 0,1,2,3 0.5
./gg 32 24 -1 0.5 train.sh
```

## Monitoring

Check XPU device status with `xpu_smi` (pre-installed in the P800 Docker image):

```bash
xpu_smi
```

Sample output:

```
+-----------------------------------------------------------------------------+
| XPU-SMI               Driver Version: 5.0.21.26    XPU-RT Version: 5.0.21   |
+-------------------------------+----------------------+----------------------+
|   0  P800 OAM           N/A   | 00000000:03:00.0 N/A |                    0 |
| N/A   37C  N/A     85W / 400W |  16384MiB / 98304MiB |     50%      Default |
+-------------------------------+----------------------+----------------------+
```

## Differences from GrabGPU

| | GrabGPU (NVIDIA) | GrabXPU (Kunlun P800) |
|---|---|---|
| Runtime | CUDA | XRE / PaddlePaddle |
| Compiler | `nvcc` | `g++` (C++ version) |
| Kernel lang | CUDA C | N/A (uses matmul / memcpy) |
| Memory API | `cudaMalloc` | `xpu_malloc` / `paddle.zeros` |
| Monitor tool | `nvidia-smi` | `xpu_smi` |

## License

MIT
