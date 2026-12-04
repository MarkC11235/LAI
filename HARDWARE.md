# Host hardware & software snapshot

Generated 2026-12-03T16:08:32-06:00 by `ai-box snapshot` on the HOST. The agent runs in a
container and cannot see host packages, kernel logs, or services directly —
treat this file as the source of truth for host facts, and regenerate it
(`ai-box snapshot`) after driver/runtime changes.

## OS / kernel

```
PRETTY_NAME="Ubuntu 26.04 LTS"
VERSION_ID="26.04"
Linux 7.0.0-44-generic x86_64
```

## CPU

```
Architecture:                            x86_64
CPU(s):                                  24
Model name:                              AMD Ryzen 9 7900X 12-Core Processor
Thread(s) per core:                      2
Core(s) per socket:                      12
Socket(s):                               1
CPU(s) scaling MHz:                      76%
Flags:                                   (see lscpu; avx512: yes)
L2 cache:                                12 MiB (12 instances)
L3 cache:                                64 MiB (2 instances)
NUMA node(s):                            1
```

## Memory

```
               total        used        free      shared  buff/cache   available
Mem:            60Gi       5.9Gi        23Gi        73Mi        31Gi        54Gi
Swap:          8.0Gi          0B       8.0Gi
```

## GPUs (lspci)

```
03:00.0 VGA compatible controller [0300]: Intel Corporation Battlemage G31 [Intel Graphics] [8086:e223]
	Subsystem: Intel Corporation Device [8086:1701]
	Kernel driver in use: xe
	Kernel modules: xe
07:00.0 VGA compatible controller [0300]: Intel Corporation Battlemage G31 [Intel Graphics] [8086:e223]
	Subsystem: Intel Corporation Device [8086:1701]
	Kernel driver in use: xe
	Kernel modules: xe
1c:00.0 VGA compatible controller [0300]: Advanced Micro Devices, Inc. [AMD/ATI] Raphael [1002:164e] (rev c2)
	Subsystem: Micro-Star International Co., Ltd. [MSI] Device [1462:7d70]
	Kernel driver in use: amdgpu
	Kernel modules: amdgpu
```

## DRM devices

```
card0  pci=0000:03:00.0  driver=xe  id=0x8086:0xe223
card1  pci=0000:1c:00.0  driver=amdgpu  id=0x1002:0x164e
card2  pci=0000:07:00.0  driver=xe  id=0x8086:0xe223

/dev/dri:
total 0
drwxr-xr-x  2 root root        180 Dec  3 14:09 by-path
crw-rw----+ 1 root video  226,   0 Dec  3 14:09 card0
crw-rw----+ 1 root video  226,   1 Dec  3 14:09 card1
crw-rw----+ 1 root video  226,   2 Dec  3 14:09 card2
crw-rw----+ 1 root render 226, 128 Dec  3 14:09 renderD128
crw-rw----+ 1 root render 226, 129 Dec  3 14:09 renderD129
crw-rw----+ 1 root render 226, 130 Dec  3 14:09 renderD130

/dev/dri/by-path:
total 0
lrwxrwxrwx+ 1 root root  8 Dec  3 14:09 pci-0000:03:00.0-card -> ../card0
lrwxrwxrwx+ 1 root root  8 Dec  3 14:09 pci-0000:03:00.0-platform-simple-framebuffer.0-card -> ../card0
lrwxrwxrwx+ 1 root root 13 Dec  3 14:09 pci-0000:03:00.0-render -> ../renderD129
lrwxrwxrwx+ 1 root root  8 Dec  3 14:09 pci-0000:07:00.0-card -> ../card2
lrwxrwxrwx+ 1 root root 13 Dec  3 14:09 pci-0000:07:00.0-render -> ../renderD130
lrwxrwxrwx+ 1 root root  8 Dec  3 14:09 pci-0000:1c:00.0-card -> ../card1
lrwxrwxrwx+ 1 root root 13 Dec  3 14:09 pci-0000:1c:00.0-render -> ../renderD128
```

## Render group

```
video
render
```

## OpenCL (clinfo -l)

```
Platform #0: Intel(R) OpenCL Graphics
 +-- Device #0: Intel(R) Arc(TM) Pro B70 Graphics
 `-- Device #1: Intel(R) Arc(TM) Pro B70 Graphics
Platform #1: Intel(R) OpenCL
 `-- Device #0: AMD Ryzen 9 7900X 12-Core Processor
```

## SYCL (sycl-ls)

```
[level_zero:gpu][level_zero:0] Intel(R) oneAPI Unified Runtime over Level-Zero V2, Intel(R) Arc(TM) Pro B70 Graphics 20.2.0 [1.15.38646+7]
[level_zero:gpu][level_zero:1] Intel(R) oneAPI Unified Runtime over Level-Zero V2, Intel(R) Arc(TM) Pro B70 Graphics 20.2.0 [1.15.38646+7]
[opencl:cpu][opencl:0] Intel(R) OpenCL, AMD Ryzen 9 7900X 12-Core Processor             OpenCL 3.0 (Build 0) [2026.21.7.0.24_160000]
[opencl:gpu][opencl:1] Intel(R) OpenCL Graphics, Intel(R) Arc(TM) Pro B70 Graphics OpenCL 3.0 NEO  [26.22.38646.7]
[opencl:gpu][opencl:2] Intel(R) OpenCL Graphics, Intel(R) Arc(TM) Pro B70 Graphics OpenCL 3.0 NEO  [26.22.38646.7]
```

## oneAPI install

```
2026.1
ccl
common
compiler
debugger
deep-learning-essentials
dev-utilities
dpl
licensing
mkl
modulefiles-setup.sh
mpi
pti
setvars.sh
support.txt
tbb
tcm
umf
2026.1
latest
```

## GPU userspace packages (host)

```
intel-gsc 1.2.0-1~26.04~ppa1
intel-ocloc 26.22.38646.7-1~26.04~ppa1
intel-opencl-icd 26.22.38646.7-1~26.04~ppa1
libigc2 2.36.5-1~26.04
libigdgmm12 22.10.0-1~26.04~ppa1
libze-dev 1.28.6-1~26.04~ppa1
libze-intel-gpu-raytracing 1.2.4-1~26.04~ppa3
libze-intel-gpu1 26.22.38646.7-1~26.04~ppa1
libze1 1.28.6-1~26.04~ppa1
linux-firmware 20260319.git217ca6e4.1ubuntu
linux-firmware-amd-graphics 20260319.git217ca6e4-0ubuntu3
linux-firmware-amd-misc 20260319.git217ca6e4-0ubuntu1.1
linux-firmware-broadcom-wireless 20260319.git217ca6e4-0ubuntu1.1
linux-firmware-intel-graphics 20260319.git217ca6e4-0ubuntu2.1
linux-firmware-intel-misc 20260319.git217ca6e4-0ubuntu1
linux-firmware-intel-wireless 20260319.git217ca6e4-0ubuntu2.1
linux-firmware-marvell-prestera 20260319.git217ca6e4-0ubuntu1
linux-firmware-marvell-wireless 20260319.git217ca6e4-0ubuntu1.1
linux-firmware-mediatek 20260319.git217ca6e4-0ubuntu1
linux-firmware-mellanox-spectrum 20260319.git217ca6e4-0ubuntu1.1
linux-firmware-misc 20260319.git217ca6e4-0ubuntu2
linux-firmware-netronome 20260319.git217ca6e4-0ubuntu1.1
linux-firmware-nvidia-graphics 20260319.git217ca6e4-0ubuntu1.1
linux-firmware-qlogic 20260319.git217ca6e4-0ubuntu1.1
linux-firmware-qualcomm-graphics 20260319.git217ca6e4-0ubuntu1.1
linux-firmware-qualcomm-misc 20260319.git217ca6e4-0ubuntu2.1
linux-firmware-qualcomm-wireless 20260319.git217ca6e4-0ubuntu1
linux-firmware-realtek 20260319.git217ca6e4-0ubuntu1.2
```

## xpu-smi

```

  Device ID     Device Information
  0             Device Name: Intel(R) Arc(TM) Pro B70 Graphics
                Device State: normal
                Vendor Name: Intel(R) Corporation
                SOC UUID: 00000000-0000-0003-0000-0000e2238086
                PCI BDF Address: 0000:03:00.0
                DRM Device: /dev/dri/card0
                Function Type: physical

  1             Device Name: Intel(R) Arc(TM) Pro B70 Graphics
                Device State: normal
                Vendor Name: Intel(R) Corporation
                SOC UUID: 00000000-0000-0007-0000-0000e2238086
                PCI BDF Address: 0000:07:00.0
                DRM Device: /dev/dri/card2
                Function Type: physical

```

## Container tooling

```
podman version 5.7.0
Docker version 29.1.3, build 29.1.3-0ubuntu4.1
```

## Container image (ai-box.lock)

```
# Generated by 'ai-box lock' — what the image actually contains. Commit it.
built_at=2026-12-03T15:52:42-06:00
image=localhost/ai-box:latest
image_id=a350920003fe
base_image=docker.io/library/ubuntu:26.04
base_digest=sha256:59ece4bf6b7ecc5850550e13c2703fd252715fa4b0108bddb402651f68274c4c
claude_code=2.1.336 (Claude Code)
codex=codex-cli 0.173.0
node=v22.22.1
python=3.14.4
os=Ubuntu 26.04.1 LTS
pkg.clinfo=3.0.25.02.14-1build1
pkg.intel-opencl-icd=26.05.37020.3-1
pkg.libigc2=2.28.4-4
pkg.libigdgmm12=22.9.0+ds1-1
pkg.libze-intel-gpu1=26.05.37020.3-1
pkg.libze1=1.28.2-2
```

## Local inference endpoints

```
127.0.0.1:9090 -> qwen36-moe-c1-mtp, qwen38-27b-c0-mtp, qwen38-27b-c0-mtp-xhigh, qwen38-27b-c1-mtp, qwen38-27b-c1-mtp-xhigh, qwen38-flash-next-low, qwen38-flash-next-medium, qwen38-vllm

```

_(Run `ai-box snapshot --sudo` to include DIMM speeds and GPU kernel/firmware log lines.)_
