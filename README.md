# SNN UAV Detection

A neuromorphic computing experiment that applies **Spiking Neural Network (SNN)** spike-encoding schemes to infrared (IR) video footage of UAVs (drones, airplanes, helicopters). The goal is to explore how biologically inspired sparse spike representations can characterise moving aerial targets against a static sky background.

---

## Overview

Traditional frame-based computer vision treats every pixel every frame, regardless of whether anything changed. SNNs, by contrast, communicate only through discrete spikes triggered by meaningful change — a property that maps naturally onto event-driven UAV detection, where the target occupies a tiny fraction of the scene.

This project runs three classical SNN encoding strategies on IR video clips and visualises the resulting spike patterns, providing intuition for which encoding best highlights a moving UAV.

---

## Encoding Methods

| Method | What it does | Key output |
|---|---|---|
| **Rate encoding** | Fires spikes with probability proportional to pixel intensity | Spike density image summed over `T` timesteps |
| **Latency encoding** | Brighter pixels fire earlier; dimmer pixels fire later | Per-pixel fire-time map (`viridis_r` colormap) |
| **Delta encoding** | Fires on positive change between consecutive frames (motion) | Accumulated spike map; raster comparing target vs background pixel |

---

## Results

Sample outputs stored in `Results/`:

| File | Description |
|---|---|
| `IR_frame.png` | Raw IR frame used as encoding input |
| `Rate_encoding.png` | Original frame · spikes at t=0 · spikes summed over 50 steps |
| `Latency_encoding.png` | Original frame · per-pixel first-spike-time map |
| `Delta_encoding.png` | First frame · last frame · accumulated delta spikes across the clip |

> **Delta spike raster** (saved to `outputs/raster_target_vs_sky.png` at runtime): two rows showing spike times for a pixel on the aircraft versus a pixel in empty sky — the target pixel spikes far more frequently.

---

## Requirements

```
Python 3.8+
torch
snntorch
opencv-python
numpy
matplotlib
```

The script is designed to run in **Google Colab** and pulls video files from Google Drive. Install the single non-standard dependency with:

```bash
pip install snntorch
```

---

## Setup & Usage

### 1. Prepare Google Drive

Create the following folder structure in your Drive:

```
MyDrive/
└── snn_demo/
    └── videos/
        ├── airplane.mp4
        └── helicopter.mp4
```

### 2. Run in Google Colab

Open `snn_uav_detection.py` (or import its Jupyter source) in Colab, mount Drive when prompted, then run all cells top-to-bottom.

Key parameters you can tune at the top of each section:

```python
VIDEO_NAME = 'airplane.mp4'   # video file to load
N_FRAMES   = 60               # number of frames to decode (~2 s at 30 fps)
SIZE       = (128, 128)       # spatial resolution; increase for more detail
T_STEPS    = 50               # SNN simulation timesteps
THRESHOLD  = 0.05             # delta-encoding sensitivity (lower = more spikes)
```

### 3. Output

Encoded visualisations are saved automatically to:

```
MyDrive/snn_demo/outputs/
├── rate_encoding.png
├── latency_encoding.png
├── delta_encoding.png
└── raster_target_vs_sky.png
```

---

## Project Structure

```
SNN_UAV_Detection/
├── snn_uav_detection.py   # Main script (exported from Colab notebook)
├── Results/               # Pre-generated sample visualisations
│   ├── IR_frame.png
│   ├── Rate_encoding.png
│   ├── Latency_encoding.png (Latency_encoding.png)
│   └── Delta_encoding.png
└── README.md
```

---

## Key Observations

- **Rate encoding** preserves the overall brightness structure of the frame but produces dense spike trains — less discriminative for a dim, small target.
- **Latency encoding** encodes relative timing, making hot (bright) UAV pixels fire first and separating them temporally from cooler background pixels.
- **Delta encoding** is the most motion-selective: only pixels that *change* between frames generate spikes. A slow-moving UAV accumulates consistent spikes in the same region, while static sky contributes near-zero activity. The spike raster clearly shows the contrast between target and background pixels.

---

## Dependencies & Libraries

- **[snnTorch](https://snntorch.readthedocs.io/)** — PyTorch-based SNN library providing `spikegen.rate`, `spikegen.latency`, and `spikegen.delta`
- **OpenCV** — video decoding and grayscale conversion
- **PyTorch** — tensor operations
- **Matplotlib** — visualisation
