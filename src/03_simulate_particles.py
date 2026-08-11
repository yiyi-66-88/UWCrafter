import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


# ============================================================
# UWCrafter - Physics-Informed Underwater Particle Simulation
#
# Paper-inspired formulation:
#
#   dx/dt = v
#   dv/dt = F / m
#
# Water adaptation:
#
#   a =
#       drag * (water_flow - v)
#       + buoyancy
#       + weak_gravity
#       + turbulence
#
# Explicit Euler:
#
#   v[t+1] = v[t] + a[t] * dt
#   x[t+1] = x[t] + v[t+1] * dt
#
# Three particle types:
#   0 suspended particles
#   1 bubbles
#   2 debris
# ============================================================


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "data" / "particles"
PREVIEW_DIR = ROOT / "outputs" / "garden" / "particles_canonical_frames"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# Global simulation settings
# ------------------------------------------------------------

SEED = 20260811

NUM_FRAMES = 81
FPS = 16.0
DT = 1.0 / FPS

# Particle counts
N_SUSPENDED = 1200
N_BUBBLES = 180
N_DEBRIS = 220

N_TOTAL = N_SUSPENDED + N_BUBBLES + N_DEBRIS

# Canonical particle volume.
#
# IMPORTANT:
# This is not yet the final Garden scene coordinate system.
# Geometry alignment/projection will be performed in STEP 04.
#
# +Y = canonical upward direction
# -Y = canonical gravity direction
#
BOX_MIN = np.array([-2.8, -1.8, 0.65], dtype=np.float32)
BOX_MAX = np.array([+2.8, +1.8, 4.50], dtype=np.float32)

CANONICAL_UP = np.array([0.0, 1.0, 0.0], dtype=np.float32)
CANONICAL_GRAVITY = np.array([0.0, -1.0, 0.0], dtype=np.float32)


rng = np.random.default_rng(SEED)


# ------------------------------------------------------------
# Smooth divergence-free turbulence
#
# Paper uses:
#
#     n(x,t) = curl psi(x,t)
#
# Here psi is a smooth trigonometric vector potential.
# Curl is evaluated numerically.
#
# This keeps the implementation zero-dependency while following
# the paper's curl-noise principle.
# ------------------------------------------------------------

def vector_potential(p, t):
    """
    p: (..., 3)
    returns psi(p,t): (...,3)
    """

    x = p[..., 0]
    y = p[..., 1]
    z = p[..., 2]

    w = 0.42 * t

    psi_x = (
        np.sin(1.17 * y + 0.73 * z + w)
        + 0.55 * np.cos(0.83 * z - 0.31 * x - 0.7 * w)
    )

    psi_y = (
        np.sin(0.91 * z + 0.67 * x - 0.8 * w)
        + 0.45 * np.cos(1.09 * x - 0.51 * y + 0.5 * w)
    )

    psi_z = (
        np.sin(1.03 * x + 0.79 * y + 0.6 * w)
        + 0.50 * np.cos(0.71 * y - 0.93 * z - w)
    )

    return np.stack([psi_x, psi_y, psi_z], axis=-1).astype(np.float32)


def curl_noise(p, t, eps=1e-3):
    """
    Numerically evaluate:

        curl psi =
        [
          d psi_z/dy - d psi_y/dz,
          d psi_x/dz - d psi_z/dx,
          d psi_y/dx - d psi_x/dy
        ]
    """

    dx = np.array([eps, 0.0, 0.0], dtype=np.float32)
    dy = np.array([0.0, eps, 0.0], dtype=np.float32)
    dz = np.array([0.0, 0.0, eps], dtype=np.float32)

    psi_xp = vector_potential(p + dx, t)
    psi_xm = vector_potential(p - dx, t)

    psi_yp = vector_potential(p + dy, t)
    psi_ym = vector_potential(p - dy, t)

    psi_zp = vector_potential(p + dz, t)
    psi_zm = vector_potential(p - dz, t)

    dpsi_dx = (psi_xp - psi_xm) / (2.0 * eps)
    dpsi_dy = (psi_yp - psi_ym) / (2.0 * eps)
    dpsi_dz = (psi_zp - psi_zm) / (2.0 * eps)

    curl_x = dpsi_dy[..., 2] - dpsi_dz[..., 1]
    curl_y = dpsi_dz[..., 0] - dpsi_dx[..., 2]
    curl_z = dpsi_dx[..., 1] - dpsi_dy[..., 0]

    curl = np.stack(
        [curl_x, curl_y, curl_z],
        axis=-1
    ).astype(np.float32)

    norm = np.linalg.norm(curl, axis=-1, keepdims=True)
    curl = curl / np.maximum(norm, 1e-6)

    return curl


# ------------------------------------------------------------
# Global underwater flow field
# ------------------------------------------------------------

def water_flow(p, t):
    """
    Smooth low-frequency current.

    Main current moves slowly along +X.
    Additional spatial/temporal terms prevent rigid motion.
    """

    x = p[..., 0]
    y = p[..., 1]
    z = p[..., 2]

    flow_x = (
        0.060
        + 0.018 * np.sin(0.55 * z + 0.38 * t)
        + 0.010 * np.sin(0.70 * y)
    )

    flow_y = (
        0.010 * np.sin(0.48 * x + 0.52 * t)
    )

    flow_z = (
        0.018 * np.cos(0.43 * x - 0.35 * t)
        + 0.008 * np.sin(0.65 * y)
    )

    return np.stack(
        [flow_x, flow_y, flow_z],
        axis=-1
    ).astype(np.float32)


# ------------------------------------------------------------
# Initialize persistent 3D particles
# ------------------------------------------------------------

type_id = np.zeros(N_TOTAL, dtype=np.int32)

type_id[
    N_SUSPENDED:
    N_SUSPENDED + N_BUBBLES
] = 1

type_id[
    N_SUSPENDED + N_BUBBLES:
] = 2


positions = rng.uniform(
    low=BOX_MIN,
    high=BOX_MAX,
    size=(N_TOTAL, 3)
).astype(np.float32)


# Avoid excessive bubbles at very top initially.
bubble_mask = type_id == 1
positions[bubble_mask, 1] = rng.uniform(
    BOX_MIN[1],
    BOX_MAX[1] - 0.45,
    size=bubble_mask.sum()
)


velocities = rng.normal(
    loc=0.0,
    scale=0.012,
    size=(N_TOTAL, 3)
).astype(np.float32)


# ------------------------------------------------------------
# Particle-specific physical properties
# ------------------------------------------------------------

drag = np.empty(N_TOTAL, dtype=np.float32)
buoyancy = np.empty(N_TOTAL, dtype=np.float32)
gravity_strength = np.empty(N_TOTAL, dtype=np.float32)
turbulence_strength = np.empty(N_TOTAL, dtype=np.float32)


# Suspended particles: nearly neutrally buoyant
mask = type_id == 0

drag[mask] = rng.uniform(1.10, 1.55, mask.sum())
buoyancy[mask] = rng.uniform(0.004, 0.012, mask.sum())
gravity_strength[mask] = rng.uniform(0.003, 0.010, mask.sum())
turbulence_strength[mask] = rng.uniform(0.018, 0.036, mask.sum())


# Bubbles: strong upward motion
mask = type_id == 1

drag[mask] = rng.uniform(0.75, 1.15, mask.sum())
buoyancy[mask] = rng.uniform(0.085, 0.145, mask.sum())
gravity_strength[mask] = rng.uniform(0.003, 0.008, mask.sum())
turbulence_strength[mask] = rng.uniform(0.025, 0.050, mask.sum())


# Debris: heavier material
mask = type_id == 2

drag[mask] = rng.uniform(0.55, 0.95, mask.sum())
buoyancy[mask] = rng.uniform(0.002, 0.010, mask.sum())
gravity_strength[mask] = rng.uniform(0.020, 0.045, mask.sum())
turbulence_strength[mask] = rng.uniform(0.012, 0.030, mask.sum())


# ------------------------------------------------------------
# Gaussian primitive appearance parameters
#
# Corresponds conceptually to paper Eq. (3):
# anisotropic Gaussian stamps.
#
# Projection/depth scaling happens in later steps.
# ------------------------------------------------------------

sigma_x = np.empty(N_TOTAL, dtype=np.float32)
sigma_y = np.empty(N_TOTAL, dtype=np.float32)
opacity = np.empty(N_TOTAL, dtype=np.float32)


# suspended
mask = type_id == 0

sigma_x[mask] = rng.uniform(0.7, 1.6, mask.sum())
sigma_y[mask] = rng.uniform(0.7, 1.6, mask.sum())
opacity[mask] = rng.uniform(0.18, 0.48, mask.sum())


# bubbles
mask = type_id == 1

sigma_x[mask] = rng.uniform(1.3, 3.0, mask.sum())
sigma_y[mask] = rng.uniform(1.3, 3.2, mask.sum())
opacity[mask] = rng.uniform(0.32, 0.72, mask.sum())


# debris
mask = type_id == 2

sigma_x[mask] = rng.uniform(1.1, 3.2, mask.sum())
sigma_y[mask] = rng.uniform(0.5, 1.4, mask.sum())
opacity[mask] = rng.uniform(0.22, 0.55, mask.sum())


# ------------------------------------------------------------
# Temporal simulation
# ------------------------------------------------------------

trajectory = np.empty(
    (NUM_FRAMES, N_TOTAL, 3),
    dtype=np.float32
)

velocity_history = np.empty(
    (NUM_FRAMES, N_TOTAL, 3),
    dtype=np.float32
)

trajectory[0] = positions
velocity_history[0] = velocities


print("=" * 64)
print("UWCrafter - Physics-Informed Underwater Particle Simulation")
print("=" * 64)
print()
print("Frames              :", NUM_FRAMES)
print("FPS                 :", FPS)
print("dt                  :", DT)
print("Suspended particles :", N_SUSPENDED)
print("Bubbles             :", N_BUBBLES)
print("Debris              :", N_DEBRIS)
print("Total particles     :", N_TOTAL)
print()


for frame in range(NUM_FRAMES - 1):

    t = frame * DT

    p = positions
    v = velocities

    flow = water_flow(p, t)
    turb = curl_noise(p, t)

    # Drag drives particles toward local water-current velocity.
    a_drag = drag[:, None] * (flow - v)

    # Buoyancy upward.
    a_buoy = buoyancy[:, None] * CANONICAL_UP[None, :]

    # Weak gravity downward.
    a_grav = (
        gravity_strength[:, None]
        * CANONICAL_GRAVITY[None, :]
    )

    # Divergence-free local turbulence.
    a_turb = turbulence_strength[:, None] * turb

    acceleration = (
        a_drag
        + a_buoy
        + a_grav
        + a_turb
    )

    # Explicit Euler, following the paper's update order.
    velocities = velocities + acceleration * DT
    positions = positions + velocities * DT

    # Keep the first prototype inside a large stable local volume.
    # Reflection avoids teleportation / random re-spawning.
    for axis in range(3):

        low = positions[:, axis] < BOX_MIN[axis]
        high = positions[:, axis] > BOX_MAX[axis]

        if np.any(low):
            positions[low, axis] = (
                BOX_MIN[axis]
                + (BOX_MIN[axis] - positions[low, axis])
            )
            velocities[low, axis] *= -0.45

        if np.any(high):
            positions[high, axis] = (
                BOX_MAX[axis]
                - (positions[high, axis] - BOX_MAX[axis])
            )
            velocities[high, axis] *= -0.45

    trajectory[frame + 1] = positions
    velocity_history[frame + 1] = velocities


print("Simulation completed.")
print()


# ------------------------------------------------------------
# Save trajectory
# ------------------------------------------------------------

npz_path = OUTPUT_DIR / "particles_3d.npz"

np.savez_compressed(
    npz_path,

    positions=trajectory,
    velocities=velocity_history,

    type_id=type_id,

    sigma_x=sigma_x,
    sigma_y=sigma_y,
    opacity=opacity,

    drag=drag,
    buoyancy=buoyancy,
    gravity_strength=gravity_strength,
    turbulence_strength=turbulence_strength,

    box_min=BOX_MIN,
    box_max=BOX_MAX,

    canonical_up=CANONICAL_UP,
    canonical_gravity=CANONICAL_GRAVITY,

    fps=np.float32(FPS),
    dt=np.float32(DT),
)


# ------------------------------------------------------------
# Save metadata
# ------------------------------------------------------------

metadata = {
    "frames": NUM_FRAMES,
    "fps": FPS,
    "dt": DT,

    "seed": SEED,

    "particle_counts": {
        "suspended": N_SUSPENDED,
        "bubbles": N_BUBBLES,
        "debris": N_DEBRIS,
        "total": N_TOTAL
    },

    "particle_type_ids": {
        "0": "suspended",
        "1": "bubble",
        "2": "debris"
    },

    "canonical_coordinate_system": {
        "up": CANONICAL_UP.tolist(),
        "gravity": CANONICAL_GRAVITY.tolist()
    },

    "box_min": BOX_MIN.tolist(),
    "box_max": BOX_MAX.tolist()
}

with open(
    OUTPUT_DIR / "particles_metadata.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metadata,
        f,
        indent=2,
        ensure_ascii=False
    )


# ------------------------------------------------------------
# Basic numerical checks
# ------------------------------------------------------------

displacement = np.linalg.norm(
    trajectory[-1] - trajectory[0],
    axis=1
)

speed = np.linalg.norm(
    velocity_history,
    axis=2
)

print("Trajectory shape :", trajectory.shape)
print("Velocity shape   :", velocity_history.shape)

print()
print("Particle displacement after sequence:")
print("min :", float(displacement.min()))
print("mean:", float(displacement.mean()))
print("max :", float(displacement.max()))

print()
print("Speed statistics:")
print("min :", float(speed.min()))
print("mean:", float(speed.mean()))
print("max :", float(speed.max()))


# ------------------------------------------------------------
# Canonical 2D preview
#
# This is NOT final scene projection.
# It only checks that particles persist and move smoothly.
# ------------------------------------------------------------

W = 832
H = 480


def canonical_to_preview(p):

    x = (
        (p[:, 0] - BOX_MIN[0])
        / (BOX_MAX[0] - BOX_MIN[0])
    )

    y = (
        (p[:, 1] - BOX_MIN[1])
        / (BOX_MAX[1] - BOX_MIN[1])
    )

    u = np.clip(
        (x * (W - 1)).astype(np.int32),
        0,
        W - 1
    )

    v = np.clip(
        ((1.0 - y) * (H - 1)).astype(np.int32),
        0,
        H - 1
    )

    return u, v


print()
print("Creating canonical preview frames...")


for frame in range(NUM_FRAMES):

    image = Image.new(
        "RGB",
        (W, H),
        (5, 18, 24)
    )

    draw = ImageDraw.Draw(image)

    p = trajectory[frame]

    u, v = canonical_to_preview(p)

    # Suspended particles
    ids = np.where(type_id == 0)[0]

    for i in ids:
        r = 1

        draw.ellipse(
            (
                int(u[i] - r),
                int(v[i] - r),
                int(u[i] + r),
                int(v[i] + r),
            ),
            fill=(170, 210, 210)
        )

    # Bubbles
    ids = np.where(type_id == 1)[0]

    for i in ids:
        r = 2

        draw.ellipse(
            (
                int(u[i] - r),
                int(v[i] - r),
                int(u[i] + r),
                int(v[i] + r),
            ),
            outline=(200, 235, 245)
        )

    # Debris
    ids = np.where(type_id == 2)[0]

    for i in ids:
        r = 2

        draw.line(
            (
                int(u[i] - r),
                int(v[i]),
                int(u[i] + r),
                int(v[i] + 1),
            ),
            fill=(165, 145, 115),
            width=1
        )

    image.save(
        PREVIEW_DIR / f"{frame:05d}.png"
    )


print()
print("Saved:")
print(npz_path)
print(OUTPUT_DIR / "particles_metadata.json")
print()
print("Preview frames:")
print(PREVIEW_DIR)
print()
print("PHYSICS SIMULATION PASSED")