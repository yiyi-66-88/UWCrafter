
from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageDraw


# ============================================================
# UWCrafter
# Geometry-Grounded Underwater Particle Projection
#
# Paper Sec. 3.3:
#
# 1. Recover scene geometry.
# 2. Fit dominant ground plane.
# 3. Align canonical gravity to scene gravity.
# 4. Project persistent 3D particles using K, R, t.
# 5. Apply scene-depth occlusion.
#
# DA3 extrinsics:
#
#       X_camera = R @ X_world + t
#
# ============================================================


ROOT = Path(__file__).resolve().parents[1]

GEOMETRY_DIR = ROOT / "data" / "geometry"
PARTICLE_DIR = ROOT / "data" / "particles"
FRAME_DIR = ROOT / "data" / "frames"

OUTPUT_DIR = ROOT / "outputs" / "garden"
PREVIEW_DIR = OUTPUT_DIR / "04_particle_projection_frames"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)


SEED = 20260811
rng = np.random.default_rng(SEED)

REF_FRAME = 40

# Frames used for ground-plane estimation
GROUND_FRAMES = [0, 20, 40, 60, 80]

# Sample lower part of image because Garden ground/table/paving
# are concentrated there.
GROUND_START_Y = 0.42

POINT_STRIDE = 7

RANSAC_ITERATIONS = 1500

# particle may be slightly behind noisy depth and still be accepted
OCCLUSION_MARGIN = 0.025


# ------------------------------------------------------------
# Load geometry
# ------------------------------------------------------------

depth = np.load(
    GEOMETRY_DIR / "depth_native.npy"
).astype(np.float32)

K_all = np.load(
    GEOMETRY_DIR / "intrinsics_native.npy"
).astype(np.float32)

E_all = np.load(
    GEOMETRY_DIR / "extrinsics.npy"
).astype(np.float32)


T, H, W = depth.shape


assert K_all.shape == (T, 3, 3)
assert E_all.shape == (T, 3, 4)


print("=" * 68)
print("UWCrafter - Geometry-Grounded Particle Projection")
print("=" * 68)
print()

print("Depth      :", depth.shape)
print("Intrinsics :", K_all.shape)
print("Extrinsics :", E_all.shape)
print("Native size:", W, "x", H)
print()


# ------------------------------------------------------------
# Load persistent 3D particle trajectories
# ------------------------------------------------------------

particle_data = np.load(
    PARTICLE_DIR / "particles_3d.npz"
)

positions_canonical = particle_data["positions"].astype(np.float32)
velocities_canonical = particle_data["velocities"].astype(np.float32)

type_id = particle_data["type_id"].astype(np.int32)

sigma_x = particle_data["sigma_x"].astype(np.float32)
sigma_y = particle_data["sigma_y"].astype(np.float32)
opacity = particle_data["opacity"].astype(np.float32)


assert positions_canonical.shape[0] == T

N = positions_canonical.shape[1]


print("Particle trajectory:", positions_canonical.shape)
print("Particle count     :", N)
print()


# ------------------------------------------------------------
# Camera helpers
# ------------------------------------------------------------

def camera_center(extrinsic):

    R = extrinsic[:, :3]
    t = extrinsic[:, 3]

    # w2c:
    #
    # Xc = R Xw + t
    #
    # camera center:
    #
    # C = -R^T t

    return -R.T @ t


def camera_to_world_points(Xc, extrinsic):

    R = extrinsic[:, :3]
    t = extrinsic[:, 3]

    return (R.T @ (Xc - t).T).T


# ------------------------------------------------------------
# Reconstruct sparse world-space point cloud
# from DA3 depth for ground direction estimation
# ------------------------------------------------------------

def unproject_frame(frame_idx):

    D = depth[frame_idx]
    K = K_all[frame_idx]
    E = E_all[frame_idx]

    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]

    y_start = int(H * GROUND_START_Y)

    ys = np.arange(
        y_start,
        H,
        POINT_STRIDE
    )

    xs = np.arange(
        0,
        W,
        POINT_STRIDE
    )

    xx, yy = np.meshgrid(xs, ys)

    z = D[yy, xx]

    valid = (
        np.isfinite(z)
        & (z > 1e-4)
    )

    # Remove very distant depth outliers.
    if np.any(valid):

        high = np.percentile(
            z[valid],
            98
        )

        valid &= z <= high

    u = xx[valid].astype(np.float32)
    v = yy[valid].astype(np.float32)
    z = z[valid].astype(np.float32)

    x = (u - cx) / fx * z
    y = (v - cy) / fy * z

    Xc = np.stack(
        [x, y, z],
        axis=1
    )

    Xw = camera_to_world_points(
        Xc,
        E
    )

    return Xw


print("[1/5] Building sparse scene point cloud...")


clouds = []

for frame_idx in GROUND_FRAMES:

    pts = unproject_frame(frame_idx)

    clouds.append(pts)

    print(
        f"frame {frame_idx:02d}:",
        len(pts),
        "points"
    )


scene_points = np.concatenate(
    clouds,
    axis=0
)


# Keep RANSAC manageable
MAX_RANSAC_POINTS = 25000

if len(scene_points) > MAX_RANSAC_POINTS:

    ids = rng.choice(
        len(scene_points),
        MAX_RANSAC_POINTS,
        replace=False
    )

    scene_points = scene_points[ids]


print("RANSAC point count:", len(scene_points))
print()


# ------------------------------------------------------------
# Fit dominant plane using RANSAC
#
# plane:
#
#       n^T p + d = 0
#
# ------------------------------------------------------------

print("[2/5] Estimating dominant ground plane...")


valid_depth_values = depth[
    np.isfinite(depth) & (depth > 0)
]

median_scene_depth = float(
    np.median(valid_depth_values)
)

RANSAC_THRESHOLD = max(
    0.025,
    0.020 * median_scene_depth
)


best_count = 0
best_normal = None
best_d = None


for _ in range(RANSAC_ITERATIONS):

    ids = rng.choice(
        len(scene_points),
        3,
        replace=False
    )

    p1, p2, p3 = scene_points[ids]

    n = np.cross(
        p2 - p1,
        p3 - p1
    )

    norm = np.linalg.norm(n)

    if norm < 1e-6:
        continue

    n = n / norm

    d = -np.dot(n, p1)

    dist = np.abs(
        scene_points @ n + d
    )

    count = int(
        np.sum(dist < RANSAC_THRESHOLD)
    )

    if count > best_count:

        best_count = count
        best_normal = n
        best_d = d


if best_normal is None:

    raise RuntimeError(
        "Ground-plane RANSAC failed."
    )


# Refine plane with PCA/SVD on inliers.

dist = np.abs(
    scene_points @ best_normal + best_d
)

inlier_mask = dist < RANSAC_THRESHOLD

inliers = scene_points[inlier_mask]

centroid = np.mean(
    inliers,
    axis=0
)

_, _, vh = np.linalg.svd(
    inliers - centroid,
    full_matrices=False
)

ground_normal = vh[-1]

ground_normal = (
    ground_normal
    / np.linalg.norm(ground_normal)
)

ground_d = -np.dot(
    ground_normal,
    centroid
)


# ------------------------------------------------------------
# Orient plane normal upward.
#
# The cameras should lie above the dominant ground plane.
# Therefore orient n toward camera centers.
# ------------------------------------------------------------

camera_centers = np.stack(
    [
        camera_center(E_all[i])
        for i in range(T)
    ],
    axis=0
)

camera_side = np.mean(
    camera_centers @ ground_normal
    + ground_d
)

if camera_side < 0:

    ground_normal *= -1.0
    ground_d *= -1.0


scene_up = ground_normal

scene_gravity = -scene_up


print("RANSAC threshold :", RANSAC_THRESHOLD)

print(
    "Plane inliers     :",
    len(inliers),
    "/",
    len(scene_points)
)

print(
    "Inlier ratio      :",
    len(inliers) / len(scene_points)
)

print()

print("Scene up direction:")
print(scene_up)

print()

print("Scene gravity direction:")
print(scene_gravity)

print()


# ------------------------------------------------------------
# Build canonical -> Garden world rotation
#
# canonical:
#
# +X = horizontal/right
# +Y = up
# +Z = forward
#
# Particle field is anchored around the middle-frame camera.
# ------------------------------------------------------------

print("[3/5] Aligning particle field with Garden geometry...")


E_ref = E_all[REF_FRAME]

R_ref = E_ref[:, :3]

# w2c R -> c2w rotation
R_c2w = R_ref.T

camera_forward = R_c2w[:, 2]


# Project reference camera forward vector onto ground plane
scene_forward = (
    camera_forward
    - scene_up
    * np.dot(
        camera_forward,
        scene_up
    )
)

forward_norm = np.linalg.norm(
    scene_forward
)

if forward_norm < 1e-5:

    raise RuntimeError(
        "Unable to establish horizontal forward direction."
    )


scene_forward /= forward_norm


# up x forward = right
scene_right = np.cross(
    scene_up,
    scene_forward
)

scene_right /= np.linalg.norm(
    scene_right
)


# Recompute forward for numerical orthogonality
scene_forward = np.cross(
    scene_right,
    scene_up
)

scene_forward /= np.linalg.norm(
    scene_forward
)


basis = np.stack(
    [
        scene_right,
        scene_up,
        scene_forward
    ],
    axis=1
)


print("Scene right:")
print(scene_right)

print()

print("Scene forward:")
print(scene_forward)

print()

print("Alignment rotation:")
print(basis)

print()


reference_center = camera_centers[
    REF_FRAME
]


# Canonical trajectory -> Garden world space.
#
# positions_canonical:
#     [T, N, 3]
#
# basis columns:
#     right, up, forward

positions_world = (
    positions_canonical
    @ basis.T
    + reference_center[None, None, :]
)

velocities_world = (
    velocities_canonical
    @ basis.T
)


# ------------------------------------------------------------
# Project particles into every DA3 frame
# ------------------------------------------------------------

print("[4/5] Projecting particles through K, R, t...")


uv_native = np.full(
    (T, N, 2),
    np.nan,
    dtype=np.float32
)

z_camera = np.full(
    (T, N),
    np.nan,
    dtype=np.float32
)

visible = np.zeros(
    (T, N),
    dtype=bool
)

gamma = np.zeros(
    (T, N),
    dtype=np.float32
)

theta = np.zeros(
    (T, N),
    dtype=np.float32
)


for frame in range(T):

    K = K_all[frame]

    R = E_all[frame, :, :3]
    t = E_all[frame, :, 3]

    Pw = positions_world[frame]

    Pc = (
        Pw @ R.T
        + t
    )

    z = Pc[:, 2]

    z_camera[frame] = z


    valid_z = z > 1e-4


    q = (
        Pc @ K.T
    )

    uv = np.full(
        (N, 2),
        np.nan,
        dtype=np.float32
    )

    uv[valid_z] = (
        q[valid_z, :2]
        / q[valid_z, 2:3]
    )

    uv_native[frame] = uv


    u = uv[:, 0]
    v = uv[:, 1]

    in_frame = (
        valid_z
        & np.isfinite(u)
        & np.isfinite(v)
        & (u >= 0)
        & (u < W)
        & (v >= 0)
        & (v < H)
    )


    # --------------------------------------------------------
    # Geometry occlusion:
    #
    # particle should be in front of the visible scene surface.
    # --------------------------------------------------------

    ids = np.where(in_frame)[0]

    if len(ids) > 0:

        ui = np.clip(
            np.rint(u[ids]).astype(np.int32),
            0,
            W - 1
        )

        vi = np.clip(
            np.rint(v[ids]).astype(np.int32),
            0,
            H - 1
        )

        scene_z = depth[
            frame,
            vi,
            ui
        ]

        scene_valid = (
            np.isfinite(scene_z)
            & (scene_z > 1e-4)
        )


        front = np.zeros(
            len(ids),
            dtype=bool
        )

        front[scene_valid] = (
            z[ids][scene_valid]
            <= scene_z[scene_valid]
            * (1.0 + OCCLUSION_MARGIN)
        )


        visible_ids = ids[front]

        visible[
            frame,
            visible_ids
        ] = True


    # --------------------------------------------------------
    # Paper Eq. (3):
    # depth-dependent Gaussian scale gamma
    # --------------------------------------------------------

    gamma_frame = (
        median_scene_depth
        / np.maximum(z, 1e-4)
    )

    gamma[frame] = np.clip(
        gamma_frame,
        0.35,
        3.0
    )


    # --------------------------------------------------------
    # Paper Eq. (9):
    # orient Gaussian primitive by projected velocity
    #
    # project P and P + v * small_dt through same camera
    # --------------------------------------------------------

    Pw2 = (
        Pw
        + velocities_world[frame] * 0.10
    )

    Pc2 = (
        Pw2 @ R.T
        + t
    )

    z2 = Pc2[:, 2]

    q2 = (
        Pc2 @ K.T
    )

    valid2 = z2 > 1e-4

    uv2 = np.copy(uv)

    uv2[valid2] = (
        q2[valid2, :2]
        / q2[valid2, 2:3]
    )

    du = uv2[:, 0] - uv[:, 0]
    dv = uv2[:, 1] - uv[:, 1]

    theta[frame] = np.arctan2(
        dv,
        du
    )


    print(
        f"frame {frame:02d}: "
        f"visible {visible[frame].sum():4d}/{N}"
    )


# ------------------------------------------------------------
# Save projected geometry
# ------------------------------------------------------------

projection_path = (
    PARTICLE_DIR
    / "projected_particles.npz"
)


np.savez_compressed(
    projection_path,

    positions_world=positions_world,
    velocities_world=velocities_world,

    uv_native=uv_native,
    z_camera=z_camera,
    visible=visible,

    gamma=gamma,
    theta=theta,

    type_id=type_id,

    sigma_x=sigma_x,
    sigma_y=sigma_y,
    opacity=opacity,

    scene_up=scene_up,
    scene_gravity=scene_gravity,

    scene_right=scene_right,
    scene_forward=scene_forward,

    alignment_rotation=basis,

    reference_camera_center=reference_center,

    native_width=np.int32(W),
    native_height=np.int32(H)
)


metadata = {
    "reference_frame": REF_FRAME,

    "native_resolution": [
        W,
        H
    ],

    "scene_up": scene_up.tolist(),

    "scene_gravity": scene_gravity.tolist(),

    "scene_right": scene_right.tolist(),

    "scene_forward": scene_forward.tolist(),

    "ground_plane": {
        "normal": scene_up.tolist(),
        "d": float(ground_d),
        "ransac_threshold": float(
            RANSAC_THRESHOLD
        ),
        "inlier_ratio": float(
            len(inliers)
            / len(scene_points)
        )
    }
}


with open(
    PARTICLE_DIR
    / "projection_metadata.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metadata,
        f,
        indent=2
    )


# ------------------------------------------------------------
# Create visual overlay on original 832x480 video
#
# Projection itself remains in DA3 native coordinates.
# This resize is ONLY for human preview.
# ------------------------------------------------------------

print()
print("[5/5] Creating Garden projection preview...")


OUT_W = 832
OUT_H = 480

sx = OUT_W / W
sy = OUT_H / H


frame_files = sorted(
    FRAME_DIR.glob("*.png")
)


if len(frame_files) != T:

    raise RuntimeError(
        f"Expected {T} RGB frames, got {len(frame_files)}"
    )


for frame in range(T):

    image = Image.open(
        frame_files[frame]
    ).convert("RGB")

    draw = ImageDraw.Draw(
        image,
        "RGBA"
    )

    ids = np.where(
        visible[frame]
    )[0]


    # Draw farther particles first.
    ids = ids[
        np.argsort(
            z_camera[frame, ids]
        )[::-1]
    ]


    for i in ids:

        u = float(
            uv_native[frame, i, 0]
            * sx
        )

        v = float(
            uv_native[frame, i, 1]
            * sy
        )

        g = float(
            gamma[frame, i]
        )


        if type_id[i] == 0:

            # suspended particle
            r = max(
                1.0,
                min(
                    3.0,
                    1.0 * g
                )
            )

            draw.ellipse(
                (
                    u - r,
                    v - r,
                    u + r,
                    v + r
                ),
                fill=(
                    220,
                    235,
                    225,
                    135
                )
            )


        elif type_id[i] == 1:

            # bubble
            r = max(
                2.0,
                min(
                    6.0,
                    2.2 * g
                )
            )

            draw.ellipse(
                (
                    u - r,
                    v - r,
                    u + r,
                    v + r
                ),
                outline=(
                    210,
                    245,
                    255,
                    190
                ),
                width=1
            )


        else:

            # debris
            length = max(
                2.0,
                min(
                    7.0,
                    2.8 * g
                )
            )

            angle = float(
                theta[frame, i]
            )

            dx = np.cos(angle) * length
            dy = np.sin(angle) * length

            draw.line(
                (
                    u - dx,
                    v - dy,
                    u + dx,
                    v + dy
                ),
                fill=(
                    180,
                    155,
                    115,
                    175
                ),
                width=1
            )


    image.save(
        PREVIEW_DIR
        / f"{frame:05d}.png"
    )


# ------------------------------------------------------------
# Summary
# ------------------------------------------------------------

visible_counts = visible.sum(axis=1)


print()
print("=" * 68)
print("GEOMETRY PROJECTION PASSED")
print("=" * 68)

print()

print("Projection file:")
print(projection_path)

print()

print("Visible particles per frame:")
print(
    "min :",
    int(
        visible_counts.min()
    )
)

print(
    "mean:",
    float(
        visible_counts.mean()
    )
)

print(
    "max :",
    int(
        visible_counts.max()
    )
)

print()

print("Preview frames:")
print(PREVIEW_DIR)
