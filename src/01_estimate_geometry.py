import os
import glob
import time

import cv2
import numpy as np
import torch

from depth_anything_3.api import DepthAnything3


# ============================================================
# Paths
# ============================================================

ROOT = "/root/autodl-tmp/underwater_ai/UWCrafter"

FRAME_DIR = os.path.join(ROOT, "data", "frames")

MODEL_DIR = os.path.join(
    ROOT,
    "models",
    "DA3-LARGE-1.1",
)

GEOMETRY_DIR = os.path.join(
    ROOT,
    "data",
    "geometry",
)

DEPTH_DIR = os.path.join(
    ROOT,
    "data",
    "depth",
)

DEPTH_VIS_DIR = os.path.join(
    DEPTH_DIR,
    "frames",
)

os.makedirs(GEOMETRY_DIR, exist_ok=True)
os.makedirs(DEPTH_DIR, exist_ok=True)
os.makedirs(DEPTH_VIS_DIR, exist_ok=True)


# ============================================================
# Parameters
# ============================================================

TARGET_WIDTH = 832
TARGET_HEIGHT = 480

PROCESS_RES = 504
FPS = 16


# ============================================================
# Check files
# ============================================================

image_paths = sorted(
    glob.glob(os.path.join(FRAME_DIR, "*.png"))
)

if len(image_paths) != 81:
    raise RuntimeError(
        f"Expected 81 frames, but found {len(image_paths)}"
    )

if not os.path.isfile(
    os.path.join(MODEL_DIR, "config.json")
):
    raise FileNotFoundError(
        os.path.join(MODEL_DIR, "config.json")
    )

if not os.path.isfile(
    os.path.join(MODEL_DIR, "model.safetensors")
):
    raise FileNotFoundError(
        os.path.join(MODEL_DIR, "model.safetensors")
    )


print("=" * 60)
print("UWCrafter - Geometry Estimation")
print("=" * 60)

print("Number of frames :", len(image_paths))
print("Model            :", MODEL_DIR)
print("GPU              :", torch.cuda.get_device_name(0))
print("CUDA             :", torch.version.cuda)
print("Process res      :", PROCESS_RES)

print()


# ============================================================
# Load model
# ============================================================

print("[1/5] Loading Depth Anything 3...")

start = time.time()

model = DepthAnything3.from_pretrained(
    MODEL_DIR,
    local_files_only=True,
)

model = model.to("cuda")
model.eval()

print(
    f"Model loaded in {time.time() - start:.2f} seconds."
)


# ============================================================
# Run inference
# ============================================================

print()
print("[2/5] Running geometry inference on 81 frames...")
print("This step may take several minutes.")
print()

start = time.time()

with torch.inference_mode():

    prediction = model.inference(
        image_paths,
        ref_view_strategy="middle",
        process_res=PROCESS_RES,
        process_res_method="upper_bound_resize",
    )

elapsed = time.time() - start

print()
print(
    f"Inference completed in {elapsed:.2f} seconds."
)


# ============================================================
# Extract results
# ============================================================

print()
print("[3/5] Extracting geometry results...")

depth = np.asarray(
    prediction.depth,
    dtype=np.float32,
)

confidence = np.asarray(
    prediction.conf,
    dtype=np.float32,
)

extrinsics = np.asarray(
    prediction.extrinsics,
    dtype=np.float32,
)

intrinsics = np.asarray(
    prediction.intrinsics,
    dtype=np.float32,
)

processed_images = np.asarray(
    prediction.processed_images,
    dtype=np.uint8,
)


print("depth shape       :", depth.shape)
print("confidence shape  :", confidence.shape)
print("extrinsics shape  :", extrinsics.shape)
print("intrinsics shape  :", intrinsics.shape)
print(
    "processed images  :",
    processed_images.shape,
)


if depth.shape[0] != 81:
    raise RuntimeError(
        "DA3 did not return 81 depth frames."
    )

if extrinsics.shape != (81, 3, 4):
    raise RuntimeError(
        f"Unexpected extrinsics shape: {extrinsics.shape}"
    )

if intrinsics.shape != (81, 3, 3):
    raise RuntimeError(
        f"Unexpected intrinsics shape: {intrinsics.shape}"
    )


# ============================================================
# Save native DA3 geometry
# ============================================================

print()
print("[4/5] Saving geometry...")

native_height = depth.shape[1]
native_width = depth.shape[2]

np.save(
    os.path.join(
        GEOMETRY_DIR,
        "depth_native.npy",
    ),
    depth,
)

np.save(
    os.path.join(
        GEOMETRY_DIR,
        "confidence_native.npy",
    ),
    confidence,
)

np.save(
    os.path.join(
        GEOMETRY_DIR,
        "extrinsics.npy",
    ),
    extrinsics,
)

np.save(
    os.path.join(
        GEOMETRY_DIR,
        "intrinsics_native.npy",
    ),
    intrinsics,
)


# ============================================================
# Resize depth to VACE / project resolution
# ============================================================

depth_832 = np.zeros(
    (
        81,
        TARGET_HEIGHT,
        TARGET_WIDTH,
    ),
    dtype=np.float32,
)

confidence_832 = np.zeros(
    (
        81,
        TARGET_HEIGHT,
        TARGET_WIDTH,
    ),
    dtype=np.float32,
)


for i in range(81):

    depth_832[i] = cv2.resize(
        depth[i],
        (TARGET_WIDTH, TARGET_HEIGHT),
        interpolation=cv2.INTER_LINEAR,
    )

    confidence_832[i] = cv2.resize(
        confidence[i],
        (TARGET_WIDTH, TARGET_HEIGHT),
        interpolation=cv2.INTER_LINEAR,
    )


np.save(
    os.path.join(
        GEOMETRY_DIR,
        "depth_832x480.npy",
    ),
    depth_832,
)

np.save(
    os.path.join(
        GEOMETRY_DIR,
        "confidence_832x480.npy",
    ),
    confidence_832,
)


# ============================================================
# Save everything into one NPZ
# ============================================================

np.savez_compressed(
    os.path.join(
        GEOMETRY_DIR,
        "geometry.npz",
    ),

    depth_native=depth,

    confidence_native=confidence,

    depth_832x480=depth_832,

    confidence_832x480=confidence_832,

    intrinsics_native=intrinsics,

    extrinsics=extrinsics,

    native_height=native_height,

    native_width=native_width,

    target_height=TARGET_HEIGHT,

    target_width=TARGET_WIDTH,
)


# ============================================================
# Depth visualization
# ============================================================

print()
print("[5/5] Creating depth visualization...")


# Use global percentiles to keep color scale stable
# across the entire video.
valid_depth = depth_832[
    np.isfinite(depth_832)
]

d_min = np.percentile(
    valid_depth,
    2.0,
)

d_max = np.percentile(
    valid_depth,
    98.0,
)

print("Depth visualization range:")
print("2% percentile  :", d_min)
print("98% percentile :", d_max)


for i in range(81):

    d = depth_832[i]

    d_norm = (
        d - d_min
    ) / (
        d_max - d_min + 1e-8
    )

    d_norm = np.clip(
        d_norm,
        0.0,
        1.0,
    )

    depth_gray = (
        d_norm * 255.0
    ).astype(np.uint8)

    # Invert:
    # near = warm / bright
    # far  = cool / dark
    depth_gray = 255 - depth_gray

    depth_color = cv2.applyColorMap(
        depth_gray,
        cv2.COLORMAP_INFERNO,
    )

    output_path = os.path.join(
        DEPTH_VIS_DIR,
        f"{i:05d}.png",
    )

    cv2.imwrite(
        output_path,
        depth_color,
    )


# ============================================================
# Finish
# ============================================================

print()
print("=" * 60)
print("GEOMETRY ESTIMATION FINISHED")
print("=" * 60)

print()
print("Native DA3 resolution:")
print(
    f"{native_width} x {native_height}"
)

print()
print("Output resolution:")
print(
    f"{TARGET_WIDTH} x {TARGET_HEIGHT}"
)

print()
print("Saved files:")

print(
    os.path.join(
        GEOMETRY_DIR,
        "geometry.npz",
    )
)

print(
    os.path.join(
        GEOMETRY_DIR,
        "depth_native.npy",
    )
)

print(
    os.path.join(
        GEOMETRY_DIR,
        "depth_832x480.npy",
    )
)

print(
    os.path.join(
        GEOMETRY_DIR,
        "intrinsics_native.npy",
    )
)

print(
    os.path.join(
        GEOMETRY_DIR,
        "extrinsics.npy",
    )
)

print()
print(
    "Depth visualization frames:",
    DEPTH_VIS_DIR,
)

print()
print(
    "Total inference time:",
    f"{elapsed:.2f} seconds",
)