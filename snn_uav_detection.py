# -*- coding: utf-8 -*-
"""SNN_UAV_Detection.ipynb
"""

!pip install snntorch --quiet

import os, cv2, torch, numpy as np
import matplotlib.pyplot as plt
from snntorch import spikegen
from google.colab import drive

drive.mount('/content/drive')

BASE   = '/content/drive/MyDrive/snn_demo'
VIDEOS = f'{BASE}/videos'
FRAMES = f'{BASE}/frames'
OUT    = f'{BASE}/outputs'
for d in [VIDEOS, FRAMES, OUT]:
    os.makedirs(d, exist_ok=True)

print("Videos found:", os.listdir(VIDEOS))

from google.colab import drive
drive.flush_and_unmount()
drive.mount('/content/drive', force_remount=True)

import os
print(os.listdir('/content/drive/MyDrive/snn_demo/videos'))

VIDEO_NAME = 'airplane.mp4'   # change to airplane.mp4 / helicopter.mp4 as needed
N_FRAMES   = 60            # ~2 seconds of a 30fps video
SIZE       = (128, 128)    # resize for speed; raise later if you want detail

cap = cv2.VideoCapture(f'{VIDEOS}/{VIDEO_NAME}')
frames = []
while len(frames) < N_FRAMES:
    ret, frame = cap.read()
    if not ret:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, SIZE)
    frames.append(gray.astype(np.float32) / 255.0)   # normalize to [0,1]
cap.release()

clip = torch.tensor(np.stack(frames))   # shape: [T, H, W]
print("Clip shape:", clip.shape)

plt.imshow(clip[0], cmap='inferno'); plt.title('First IR frame'); plt.axis('off')
plt.show()

"""Rate encoding"""

frame0 = clip[0]                    # [H, W]
T_STEPS = 50

rate_spikes = spikegen.rate(frame0.unsqueeze(0), num_steps=T_STEPS).squeeze(1)
# shape: [T_STEPS, H, W] — each timestep is a binary spike image

fig, ax = plt.subplots(1, 3, figsize=(12, 4))
ax[0].imshow(frame0, cmap='inferno');            ax[0].set_title('Original IR frame')
ax[1].imshow(rate_spikes[0], cmap='gray');       ax[1].set_title('Spikes at t=0')
ax[2].imshow(rate_spikes.sum(0), cmap='inferno');ax[2].set_title(f'Spikes summed over {T_STEPS} steps')
for a in ax: a.axis('off')
plt.savefig(f'{OUT}/rate_encoding.png', dpi=150, bbox_inches='tight')
plt.show()

"""latency encoding"""

lat_spikes = spikegen.latency(frame0.unsqueeze(0), num_steps=T_STEPS,
                              normalize=True, linear=True).squeeze(1)

# For each pixel, find WHEN it fired
first_spike = lat_spikes.argmax(0).float()
first_spike[lat_spikes.sum(0) == 0] = T_STEPS   # never fired

fig, ax = plt.subplots(1, 2, figsize=(9, 4))
ax[0].imshow(frame0, cmap='inferno');  ax[0].set_title('Original IR frame')
im = ax[1].imshow(first_spike, cmap='viridis_r'); ax[1].set_title('Spike time (bright = earlier)')
plt.colorbar(im, ax=ax[1], label='timestep')
for a in ax: a.axis('off')
plt.savefig(f'{OUT}/latency_encoding.png', dpi=150, bbox_inches='tight')
plt.show()

"""delta encoding"""

THRESHOLD = 0.05   # tune: lower = more sensitive, more noise spikes

flat = clip.reshape(clip.shape[0], -1)                 # [T, H*W]
delta_spikes = spikegen.delta(flat, threshold=THRESHOLD, off_spike=False)
delta_spikes = delta_spikes.reshape(clip.shape)        # back to [T, H, W]

spike_map = delta_spikes.sum(0)   # where activity happened across the clip

fig, ax = plt.subplots(1, 3, figsize=(13, 4))
ax[0].imshow(clip[0], cmap='inferno');       ax[0].set_title('First frame')
ax[1].imshow(clip[-1], cmap='inferno');      ax[1].set_title('Last frame')
ax[2].imshow(spike_map, cmap='hot');         ax[2].set_title('Accumulated delta spikes')
for a in ax: a.axis('off')
plt.savefig(f'{OUT}/delta_encoding.png', dpi=150, bbox_inches='tight')
plt.show()

total = delta_spikes.numel()
print(f"Spike sparsity: {100 * delta_spikes.sum().item() / total:.2f}% of pixels fired")

"""Spike raster of target vs background"""

# Pick a pixel ON the aircraft and one in empty sky (click values from the plots above)
target_px = (64, 64)    # ← adjust to lie on the drone
sky_px    = (10, 10)    # ← adjust to lie on empty background

fig, ax = plt.subplots(2, 1, figsize=(10, 3), sharex=True)
ax[0].eventplot(np.where(delta_spikes[:, *target_px].numpy())[0], color='crimson')
ax[0].set_ylabel('Target'); ax[0].set_yticks([])
ax[1].eventplot(np.where(delta_spikes[:, *sky_px].numpy())[0], color='gray')
ax[1].set_ylabel('Sky'); ax[1].set_yticks([]); ax[1].set_xlabel('Frame (time)')
plt.suptitle('Delta spikes: target pixel vs background pixel')
plt.savefig(f'{OUT}/raster_target_vs_sky.png', dpi=150, bbox_inches='tight')
plt.show()

