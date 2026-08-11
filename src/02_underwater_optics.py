import os
import glob
import subprocess

import cv2
import numpy as np


# ============================================================
# Project paths
# ============================================================

ROOT = "/root/autodl-tmp/underwater_ai/UWCrafter"

FRAME_DIR = os.path.join(
    ROOT,
    "data",
    "frames",
)

DEPTH_PATH = os.path.join(
    ROOT,
    "data",
    "geometry",
    "depth_832x480.npy",
)

OUTPUT_FRAME_DIR = os.path.join(
    ROOT,
    "outputs",
    "underwater_physics_frames",
)

OUTPUT_VIDEO = os.path.join(
    ROOT,
    "outputs",
    "02_underwater_physics.mp4",
)


# ============================================================
# Video settings
# ============================================================

WIDTH = 832
HEIGHT = 480
FPS = 16
NUM_FRAMES = 81


# ============================================================
# Underwater optical parameters
# ============================================================
#
# beta_R > beta_G > beta_B
#
# Red light is attenuated most strongly.
# Blue light is attenuated least strongly.
#
# These values operate on normalized relative depth,
# not metric depth in meters.
# ============================================================

BETA_RGB = np.array(
    [2.60, 1.20, 0.65],
    dtype=np.float32,
)

# Deep blue-green environmental light
AMBIENT_RGB = np.array(
    [0.025, 0.260, 0.350],
    dtype=np.float32,
)

# Overall strength of attenuation
ATTENUATION_STRENGTH = 1.15

# Additional back-scattering / haze
SCATTER_STRENGTH = 1.35
SCATTER_MIX = 0.18

# Depth-dependent darkening
DEPTH_DARKEN = 0.22

# Small global underwater color adjustment
COLOR_GAIN_RGB = np.array(
    [0.92, 1.01, 1.06],
    dtype=np.float32,
)

# Temporal smoothing of depth
# Larger = follow current frame more strongly
TEMPORAL_ALPHA = 0.78


# ============================================================
# Utility
# ============================================================

def normalize_depth_global(depth):
    """
    Convert DA3 relative depth to a stable 0~1 range.

    0 = near
    1 = far

    Global percentiles are used across all 81 frames
    to reduce temporal color flickering.
    """

    valid = depth[
        np.isfinite(depth) & (depth > 0)
    ]

    if valid.size == 0:
        raise RuntimeError(
            "No valid depth values found."
        )

    near = np.percentile(valid, 3.0)
    far = np.percentile(valid, 97.0)

    print("Depth normalization:")
    print("near (3%) :", float(near))
    print("far  (97%):", float(far))

    norm = (
        depth - near
    ) / (
        far - near + 1e-8
    )

    norm = np.clip(
        norm,
        0.0,
        1.0,
    )

    # Slight nonlinear mapping.
    # Makes medium/far regions more visually obvious.
    norm = np.power(
        norm,
        0.90,
    )

    return norm.astype(
        np.float32
    )


def underwater_render(
    image_rgb,
    depth_norm,
):
    """
    Physics-inspired underwater image formation.

    I_c =
        J_c * exp(-beta_c * d)
        +
        A_c * (1 - exp(-beta_c * d))
    """

    image = (
        image_rgb.astype(np.float32)
        / 255.0
    )

    d = depth_norm[..., None]

    # --------------------------------------------------------
    # 1. Wavelength-dependent attenuation
    # --------------------------------------------------------

    transmission = np.exp(
        -BETA_RGB[None, None, :]
        * d
        * ATTENUATION_STRENGTH
    )

    direct = (
        image
        * transmission
    )


    # --------------------------------------------------------
    # 2. Back-scattering
    # --------------------------------------------------------

    backscatter = (
        AMBIENT_RGB[None, None, :]
        *
        (
            1.0
            -
            transmission
        )
    )

    underwater = (
        direct
        +
        backscatter
    )


    # --------------------------------------------------------
    # 3. Additional volumetric water haze
    # --------------------------------------------------------

    haze = (
        1.0
        -
        np.exp(
            -SCATTER_STRENGTH
            * d
        )
    )

    underwater = (
        underwater
        * (
            1.0
            -
            SCATTER_MIX
            * haze
        )
        +
        AMBIENT_RGB[
            None,
            None,
            :
        ]
        * SCATTER_MIX
        * haze
    )


    # --------------------------------------------------------
    # 4. Depth-dependent illumination loss
    # --------------------------------------------------------

    illumination = (
        1.0
        -
        DEPTH_DARKEN
        * d
    )

    underwater = (
        underwater
        * illumination
    )


    # --------------------------------------------------------
    # 5. Small blue-green color cast
    # --------------------------------------------------------

    underwater = (
        underwater
        *
        COLOR_GAIN_RGB[
            None,
            None,
            :
        ]
    )


    # --------------------------------------------------------
    # 6. Gentle gamma correction
    # --------------------------------------------------------

    underwater = np.clip(
        underwater,
        0.0,
        1.0,
    )

    underwater = np.power(
        underwater,
        0.96,
    )

    underwater = np.clip(
        underwater,
        0.0,
        1.0,
    )

    return (
        underwater
        * 255.0
    ).astype(
        np.uint8
    )


# ============================================================
# Main
# ============================================================

print("=" * 60)
print("UWCrafter - Underwater Optical Rendering")
print("=" * 60)


# ------------------------------------------------------------
# Load RGB frames
# ------------------------------------------------------------

frame_paths = sorted(
    glob.glob(
        os.path.join(
            FRAME_DIR,
            "*.png",
        )
    )
)

if len(frame_paths) != NUM_FRAMES:
    raise RuntimeError(
        f"Expected {NUM_FRAMES} RGB frames, "
        f"found {len(frame_paths)}"
    )


# ------------------------------------------------------------
# Load depth
# ------------------------------------------------------------

if not os.path.isfile(
    DEPTH_PATH
):
    raise FileNotFoundError(
        DEPTH_PATH
    )

depth = np.load(
    DEPTH_PATH
).astype(
    np.float32
)

print(
    "Depth shape:",
    depth.shape,
)

if depth.shape != (
    NUM_FRAMES,
    HEIGHT,
    WIDTH,
):
    raise RuntimeError(
        f"Unexpected depth shape: "
        f"{depth.shape}"
    )


# ------------------------------------------------------------
# Normalize depth using one scale for the whole video
# ------------------------------------------------------------

depth_norm = normalize_depth_global(
    depth
)


# ------------------------------------------------------------
# Prepare output
# ------------------------------------------------------------

os.makedirs(
    OUTPUT_FRAME_DIR,
    exist_ok=True,
)

# Remove old frames
for old_file in glob.glob(
    os.path.join(
        OUTPUT_FRAME_DIR,
        "*.png",
    )
):
    os.remove(
        old_file
    )


# ------------------------------------------------------------
# Render frame by frame
# ------------------------------------------------------------

print()
print(
    "Rendering underwater frames..."
)

previous_depth = None


for i, frame_path in enumerate(
    frame_paths
):

    frame_bgr = cv2.imread(
        frame_path,
        cv2.IMREAD_COLOR,
    )

    if frame_bgr is None:
        raise RuntimeError(
            f"Cannot read: {frame_path}"
        )

    if frame_bgr.shape[:2] != (
        HEIGHT,
        WIDTH,
    ):
        raise RuntimeError(
            f"Unexpected RGB size: "
            f"{frame_bgr.shape}"
        )


    # BGR -> RGB
    frame_rgb = cv2.cvtColor(
        frame_bgr,
        cv2.COLOR_BGR2RGB,
    )


    # --------------------------------------------------------
    # Smooth depth spatially
    # --------------------------------------------------------

    current_depth = cv2.GaussianBlur(
        depth_norm[i],
        (0, 0),
        sigmaX=1.1,
        sigmaY=1.1,
    )


    # --------------------------------------------------------
    # Light temporal smoothing
    # --------------------------------------------------------

    if previous_depth is None:

        smooth_depth = (
            current_depth
        )

    else:

        smooth_depth = (
            TEMPORAL_ALPHA
            * current_depth
            +
            (
                1.0
                -
                TEMPORAL_ALPHA
            )
            * previous_depth
        )

    previous_depth = (
        smooth_depth.copy()
    )


    # --------------------------------------------------------
    # Underwater rendering
    # --------------------------------------------------------

    result_rgb = underwater_render(
        frame_rgb,
        smooth_depth,
    )


    # RGB -> BGR
    result_bgr = cv2.cvtColor(
        result_rgb,
        cv2.COLOR_RGB2BGR,
    )


    output_path = os.path.join(
        OUTPUT_FRAME_DIR,
        f"{i:05d}.png",
    )

    cv2.imwrite(
        output_path,
        result_bgr,
    )


    if (
        i == 0
        or
        (i + 1) % 10 == 0
        or
        i == NUM_FRAMES - 1
    ):

        print(
            f"Rendered "
            f"{i + 1:02d}"
            f"/"
            f"{NUM_FRAMES}"
        )


# ============================================================
# Create MP4 using ffmpeg
# ============================================================

print()
print(
    "Encoding underwater video..."
)

cmd = [
    "ffmpeg",
    "-y",

    "-framerate",
    str(FPS),

    "-i",
    os.path.join(
        OUTPUT_FRAME_DIR,
        "%05d.png",
    ),

    "-c:v",
    "libx264",

    "-pix_fmt",
    "yuv420p",

    "-crf",
    "18",

    OUTPUT_VIDEO,
]

subprocess.run(
    cmd,
    check=True,
)


# ============================================================
# Finish
# ============================================================

print()
print("=" * 60)
print("UNDERWATER OPTICAL RENDERING FINISHED")
print("=" * 60)

print()
print(
    "Output video:"
)

print(
    OUTPUT_VIDEO
)

print()
print(
    "Output frames:"
)

print(
    OUTPUT_FRAME_DIR
)