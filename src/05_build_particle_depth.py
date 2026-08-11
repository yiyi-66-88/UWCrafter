
from pathlib import Path
import numpy as np
from PIL import Image


# ============================================================
# UWCrafter
# STEP 05 - Particle-Augmented Depth Construction
#
# Inputs:
#   G_t : original DA3 scene depth
#   projected 3D particles:
#       uv, z, Gaussian scale, orientation, visibility
#
# Output:
#   E_t : particle-augmented depth
#
# Paper-inspired:
#   - anisotropic Gaussian particle primitive
#   - depth-dependent scale gamma
#   - camera-consistent projected particle depth
#
# Our implementation:
#   soft Gaussian z-buffer fusion
# ============================================================


ROOT = Path(__file__).resolve().parents[1]

GEOMETRY_DIR = ROOT / "data" / "geometry"
PARTICLE_DIR = ROOT / "data" / "particles"

OUTPUT_DIR = ROOT / "outputs" / "garden"
AUG_FRAME_DIR = OUTPUT_DIR / "05_particle_depth_frames"
CMP_FRAME_DIR = OUTPUT_DIR / "05_particle_depth_compare_frames"

AUG_FRAME_DIR.mkdir(parents=True, exist_ok=True)
CMP_FRAME_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# Settings
# ------------------------------------------------------------

TARGET_W = 832
TARGET_H = 480

# Gaussian support radius = RADIUS_SIGMA * sigma
RADIUS_SIGMA = 3.0

# Ignore extremely weak Gaussian tails
ALPHA_THRESHOLD = 0.025

# Slightly strengthen particle cue so that the later diffusion model
# can recognize the structured dynamic condition.
PARTICLE_STRENGTH = 0.90

# Type-dependent visual scale
#
# 0 = suspended
# 1 = bubble
# 2 = debris
TYPE_SCALE = {
    0: 1.6,
    1: 2.0,
    2: 1.8,
}


# ------------------------------------------------------------
# Load scene geometry G_t
# ------------------------------------------------------------

scene_depth = np.load(
    GEOMETRY_DIR / "depth_native.npy"
).astype(np.float32)

T, H, W = scene_depth.shape

print("=" * 70)
print("UWCrafter - Particle-Augmented Depth")
print("=" * 70)
print()
print("Scene depth :", scene_depth.shape)
print("Native size :", W, "x", H)


# ------------------------------------------------------------
# Load projected particles
# ------------------------------------------------------------

p = np.load(
    PARTICLE_DIR / "projected_particles.npz"
)

uv = p["uv_native"].astype(np.float32)
z_camera = p["z_camera"].astype(np.float32)
visible = p["visible"].astype(bool)

gamma = p["gamma"].astype(np.float32)
theta = p["theta"].astype(np.float32)

type_id = p["type_id"].astype(np.int32)

sigma_x = p["sigma_x"].astype(np.float32)
sigma_y = p["sigma_y"].astype(np.float32)
opacity = p["opacity"].astype(np.float32)


assert uv.shape[:2] == visible.shape
assert uv.shape[0] == T

N = uv.shape[1]

print("Particles   :", N)
print("Projection  :", uv.shape)
print()


# ------------------------------------------------------------
# Buffers
# ------------------------------------------------------------

# E_t starts from original scene depth G_t
augmented_depth = scene_depth.copy()

# Pure particle depth; inf means no particle there
particle_depth = np.full(
    (T, H, W),
    np.inf,
    dtype=np.float32
)

# Gaussian particle confidence / opacity map
particle_alpha = np.zeros(
    (T, H, W),
    dtype=np.float32
)

# Count how many particle stamps affect each pixel
particle_hits = np.zeros(
    (T, H, W),
    dtype=np.uint16
)


# ------------------------------------------------------------
# Gaussian renderer
# ------------------------------------------------------------

def render_particle(
    frame_idx,
    particle_idx,
):
    """
    Render one rotated anisotropic Gaussian stamp.

    The Gaussian is centered at the projected particle location.
    sigma is scaled by depth-dependent gamma.
    """

    u = float(uv[frame_idx, particle_idx, 0])
    v = float(uv[frame_idx, particle_idx, 1])

    zp = float(z_camera[frame_idx, particle_idx])

    if not np.isfinite(u) or not np.isfinite(v):
        return

    if not np.isfinite(zp) or zp <= 1e-4:
        return

    typ = int(type_id[particle_idx])

    scale = TYPE_SCALE.get(typ, 1.0)

    sx = (
        float(sigma_x[particle_idx])
        * float(gamma[frame_idx, particle_idx])
        * scale
    )

    sy = (
        float(sigma_y[particle_idx])
        * float(gamma[frame_idx, particle_idx])
        * scale
    )

    # Prevent degenerate or huge kernels
    sx = np.clip(sx, 0.75, 10.0)
    sy = np.clip(sy, 0.75, 10.0)

    angle = float(theta[frame_idx, particle_idx])

    # Bounding radius large enough for rotated ellipse
    r = int(
        np.ceil(
            RADIUS_SIGMA * max(sx, sy)
        )
    )

    x0 = max(0, int(np.floor(u)) - r)
    x1 = min(W - 1, int(np.ceil(u)) + r)

    y0 = max(0, int(np.floor(v)) - r)
    y1 = min(H - 1, int(np.ceil(v)) + r)

    if x1 < x0 or y1 < y0:
        return

    xs = np.arange(
        x0,
        x1 + 1,
        dtype=np.float32
    )

    ys = np.arange(
        y0,
        y1 + 1,
        dtype=np.float32
    )

    xx, yy = np.meshgrid(xs, ys)

    dx = xx - u
    dy = yy - v

    c = np.cos(angle)
    s = np.sin(angle)

    # Rotate coordinates into Gaussian principal axes
    xr = c * dx + s * dy
    yr = -s * dx + c * dy

    g = np.exp(
        -0.5 * (
            (xr / sx) ** 2
            +
            (yr / sy) ** 2
        )
    )

    a = (
        g
        * float(opacity[particle_idx])
        * PARTICLE_STRENGTH
    )

    valid_gaussian = a >= ALPHA_THRESHOLD

    if not np.any(valid_gaussian):
        return

    scene_patch = scene_depth[
        frame_idx,
        y0:y1 + 1,
        x0:x1 + 1
    ]

    aug_patch = augmented_depth[
        frame_idx,
        y0:y1 + 1,
        x0:x1 + 1
    ]

    pdepth_patch = particle_depth[
        frame_idx,
        y0:y1 + 1,
        x0:x1 + 1
    ]

    alpha_patch = particle_alpha[
        frame_idx,
        y0:y1 + 1,
        x0:x1 + 1
    ]

    hits_patch = particle_hits[
        frame_idx,
        y0:y1 + 1,
        x0:x1 + 1
    ]


    # --------------------------------------------------------
    # Geometry-aware z test
    #
    # Particle must lie in front of the visible scene surface.
    # --------------------------------------------------------

    scene_valid = (
        np.isfinite(scene_patch)
        & (scene_patch > 1e-4)
    )

    in_front = (
        (~scene_valid)
        |
        (zp <= scene_patch * 1.03)
    )

    mask = (
        valid_gaussian
        & in_front
    )

    if not np.any(mask):
        return


    # --------------------------------------------------------
    # Soft z-buffer
    #
    # If several particles overlap:
    # keep the closest particle depth.
    # --------------------------------------------------------

    closer = (
        mask
        & (zp < pdepth_patch)
    )

    pdepth_patch[closer] = zp


    # Accumulate strongest Gaussian cue
    alpha_patch[mask] = np.maximum(
        alpha_patch[mask],
        a[mask]
    )

    hits_patch[mask] += 1


    # --------------------------------------------------------
    # Particle-Augmented Depth E_t
    #
    # Smoothly blend:
    #
    # E = (1-a) G + a Z_particle
    #
    # Because Z_particle is in front of G, the Gaussian appears
    # as a coherent depth primitive rather than a hard disk.
    # --------------------------------------------------------

    local_a = np.clip(
        a,
        0.0,
        0.95
    )

    blend_mask = (
        mask
        & scene_valid
    )

    aug_patch[blend_mask] = (
        (1.0 - local_a[blend_mask])
        * scene_patch[blend_mask]
        +
        local_a[blend_mask]
        * zp
    )

    # If scene depth is invalid, directly use particle depth
    invalid_scene_particle = (
        mask
        & (~scene_valid)
    )

    aug_patch[
        invalid_scene_particle
    ] = zp


# ------------------------------------------------------------
# Render all frames
# ------------------------------------------------------------

print("[1/4] Rendering Gaussian particles into depth maps...")

visible_counts = []

for frame in range(T):

    ids = np.where(
        visible[frame]
    )[0]

    # Draw far → near; closest particle wins in z-buffer
    if len(ids) > 0:

        order = np.argsort(
            z_camera[frame, ids]
        )[::-1]

        ids = ids[order]

    for i in ids:
        render_particle(
            frame,
            int(i)
        )

    visible_counts.append(
        int(len(ids))
    )

    print(
        f"frame {frame:02d}: "
        f"{len(ids):4d} projected particles, "
        f"{np.count_nonzero(particle_alpha[frame] > 0):6d} particle pixels"
    )


# ------------------------------------------------------------
# Resize float maps to 832x480 for VACE-side conditioning
#
# Native geometry remains untouched for all actual projection.
# ------------------------------------------------------------

print()
print("[2/4] Building 832x480 conditioning maps...")


def resize_float_map(arr, width, height):

    out = np.empty(
        (arr.shape[0], height, width),
        dtype=np.float32
    )

    for i in range(arr.shape[0]):

        img = Image.fromarray(
            arr[i].astype(np.float32),
            mode="F"
        )

        img = img.resize(
            (width, height),
            Image.Resampling.BILINEAR
        )

        out[i] = np.asarray(
            img,
            dtype=np.float32
        )

    return out


augmented_depth_832 = resize_float_map(
    augmented_depth,
    TARGET_W,
    TARGET_H
)

particle_alpha_832 = resize_float_map(
    particle_alpha,
    TARGET_W,
    TARGET_H
)


# ------------------------------------------------------------
# Save numeric conditions
# ------------------------------------------------------------

print()
print("[3/4] Saving numeric conditions...")


np.save(
    PARTICLE_DIR / "particle_depth_native.npy",
    particle_depth
)

np.save(
    PARTICLE_DIR / "particle_alpha_native.npy",
    particle_alpha
)

np.save(
    PARTICLE_DIR / "particle_augmented_depth_native.npy",
    augmented_depth
)

np.save(
    PARTICLE_DIR / "particle_augmented_depth_832x480.npy",
    augmented_depth_832
)

np.save(
    PARTICLE_DIR / "particle_alpha_832x480.npy",
    particle_alpha_832
)


# ------------------------------------------------------------
# Visualization
# ------------------------------------------------------------

print()
print("[4/4] Creating depth visualization...")


valid = scene_depth[
    np.isfinite(scene_depth)
    & (scene_depth > 0)
]

near = float(
    np.percentile(valid, 2)
)

far = float(
    np.percentile(valid, 98)
)


print("Visualization near:", near)
print("Visualization far :", far)


def depth_to_gray(d):

    x = (
        np.clip(d, near, far)
        - near
    ) / max(
        far - near,
        1e-6
    )

    # Near = bright, far = dark
    x = 1.0 - x

    return np.clip(
        x * 255.0,
        0,
        255
    ).astype(np.uint8)


for frame in range(T):

    # VACE-size augmented condition
    aug_gray = depth_to_gray(
        augmented_depth_832[frame]
    )

    aug_img = Image.fromarray(
        aug_gray,
        mode="L"
    ).convert("RGB")

    aug_img.save(
        AUG_FRAME_DIR
        / f"{frame:05d}.png"
    )


    # Compare original geometry vs dynamic geometry
    original = Image.fromarray(
        depth_to_gray(
            resize_float_map(
                scene_depth[
                    frame:frame + 1
                ],
                TARGET_W,
                TARGET_H
            )[0]
        ),
        mode="L"
    ).convert("RGB")

    compare = Image.new(
        "RGB",
        (
            TARGET_W * 2,
            TARGET_H
        )
    )

    compare.paste(
        original,
        (0, 0)
    )

    compare.paste(
        aug_img,
        (TARGET_W, 0)
    )

    compare.save(
        CMP_FRAME_DIR
        / f"{frame:05d}.png"
    )


# ------------------------------------------------------------
# Final checks
# ------------------------------------------------------------

particle_pixel_count = np.count_nonzero(
    particle_alpha > 0
)

changed = np.abs(
    augmented_depth
    - scene_depth
)

changed_pixel_count = np.count_nonzero(
    changed > 1e-6
)


print()
print("=" * 70)
print("PARTICLE-AUGMENTED DEPTH PASSED")
print("=" * 70)

print()
print("Original geometry G_t:")
print(scene_depth.shape)

print()
print("Dynamics condition E_t:")
print(augmented_depth.shape)

print()
print("Dynamics condition E_t @ VACE size:")
print(augmented_depth_832.shape)

print()
print("Particle pixels :", particle_pixel_count)
print("Changed pixels  :", changed_pixel_count)

print()
print("Saved:")
print(
    PARTICLE_DIR
    / "particle_augmented_depth_native.npy"
)
print(
    PARTICLE_DIR
    / "particle_augmented_depth_832x480.npy"
)

print()
print("Visualization:")
print(AUG_FRAME_DIR)
print(CMP_FRAME_DIR)
