
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


# ============================================================
# UWCrafter
# STEP 06 - Final Appearance Anchor Construction
#
# Paper:
#
# edited first frame I'_0
#        +
# projected particle effects
#        ↓
#       I~_0
#
# Final Appearance Anchor:
#
#       A = { I~_0, P_vid }
#
# ============================================================


ROOT = Path(__file__).resolve().parents[1]

ANCHOR_DIR = ROOT / "data" / "anchors"
PARTICLE_DIR = ROOT / "data" / "particles"
OUTPUT_DIR = ROOT / "outputs" / "garden"

ANCHOR_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


INPUT_ANCHOR = (
    ANCHOR_DIR
    / "garden_underwater_anchor.png"
)

OUTPUT_ANCHOR = (
    ANCHOR_DIR
    / "garden_final_anchor.png"
)

OUTPUT_PREVIEW = (
    OUTPUT_DIR
    / "06_final_anchor.png"
)


TARGET_W = 832
TARGET_H = 480

FRAME = 0


# ------------------------------------------------------------
# Load edited underwater first frame I'_0
# ------------------------------------------------------------

if not INPUT_ANCHOR.exists():
    raise FileNotFoundError(
        f"\nMissing underwater anchor:\n{INPUT_ANCHOR}\n"
        "Upload the edited Garden first frame first."
    )


anchor = Image.open(
    INPUT_ANCHOR
).convert("RGB")


# Resize while preserving aspect ratio + center crop
src_w, src_h = anchor.size

target_ratio = TARGET_W / TARGET_H
src_ratio = src_w / src_h

if src_ratio > target_ratio:

    new_h = TARGET_H
    new_w = round(
        src_w * TARGET_H / src_h
    )

else:

    new_w = TARGET_W
    new_h = round(
        src_h * TARGET_W / src_w
    )


anchor = anchor.resize(
    (new_w, new_h),
    Image.Resampling.LANCZOS
)

left = (
    new_w - TARGET_W
) // 2

top = (
    new_h - TARGET_H
) // 2

anchor = anchor.crop(
    (
        left,
        top,
        left + TARGET_W,
        top + TARGET_H
    )
)


# ------------------------------------------------------------
# Load geometry-grounded particles
# ------------------------------------------------------------

data = np.load(
    PARTICLE_DIR
    / "projected_particles.npz"
)


uv = data[
    "uv_native"
][FRAME].astype(np.float32)

z = data[
    "z_camera"
][FRAME].astype(np.float32)

visible = data[
    "visible"
][FRAME].astype(bool)

gamma = data[
    "gamma"
][FRAME].astype(np.float32)

theta = data[
    "theta"
][FRAME].astype(np.float32)

type_id = data[
    "type_id"
].astype(np.int32)

sigma_x = data[
    "sigma_x"
].astype(np.float32)

sigma_y = data[
    "sigma_y"
].astype(np.float32)

opacity = data[
    "opacity"
].astype(np.float32)


native_w = int(
    data["native_width"]
)

native_h = int(
    data["native_height"]
)


sx = TARGET_W / native_w
sy = TARGET_H / native_h


print("=" * 68)
print("UWCrafter - Final Appearance Anchor")
print("=" * 68)
print()

print("Input anchor      :", INPUT_ANCHOR)
print("Anchor size       :", anchor.size)
print("Native projection :", native_w, "x", native_h)
print("Output            :", TARGET_W, "x", TARGET_H)
print()

print(
    "Visible particles:",
    int(visible.sum())
)


# ------------------------------------------------------------
# Separate particle layers
#
# We render soft cues rather than harsh synthetic dots,
# because the diffusion model should interpret them as
# underwater media rather than graphic annotations.
# ------------------------------------------------------------

suspended_layer = Image.new(
    "RGBA",
    (TARGET_W, TARGET_H),
    (0, 0, 0, 0)
)

bubble_layer = Image.new(
    "RGBA",
    (TARGET_W, TARGET_H),
    (0, 0, 0, 0)
)

debris_layer = Image.new(
    "RGBA",
    (TARGET_W, TARGET_H),
    (0, 0, 0, 0)
)


draw_suspended = ImageDraw.Draw(
    suspended_layer,
    "RGBA"
)

draw_bubble = ImageDraw.Draw(
    bubble_layer,
    "RGBA"
)

draw_debris = ImageDraw.Draw(
    debris_layer,
    "RGBA"
)


ids = np.where(
    visible
)[0]


# far → near
ids = ids[
    np.argsort(
        z[ids]
    )[::-1]
]


for i in ids:

    u = float(
        uv[i, 0] * sx
    )

    v = float(
        uv[i, 1] * sy
    )

    g = float(
        gamma[i]
    )

    alpha = float(
        np.clip(
            opacity[i],
            0.0,
            1.0
        )
    )


    # ========================================================
    # suspended particle
    # ========================================================

    if type_id[i] == 0:

        r = np.clip(
            0.8 * g,
            0.7,
            3.0
        )

        a = int(
            100 * alpha
        )

        draw_suspended.ellipse(
            (
                u - r,
                v - r,
                u + r,
                v + r
            ),
            fill=(
                205,
                225,
                215,
                a
            )
        )


    # ========================================================
    # bubbles
    # ========================================================

    elif type_id[i] == 1:

        rx = np.clip(
            1.8 * g,
            1.5,
            7.0
        )

        ry = np.clip(
            2.1 * g,
            1.8,
            8.0
        )

        a = int(
            150 * alpha
        )

        draw_bubble.ellipse(
            (
                u - rx,
                v - ry,
                u + rx,
                v + ry
            ),
            outline=(
                220,
                245,
                250,
                a
            ),
            width=1
        )


        # subtle highlight
        draw_bubble.ellipse(
            (
                u - rx * 0.35,
                v - ry * 0.55,
                u,
                v - ry * 0.15
            ),
            fill=(
                245,
                255,
                255,
                int(a * 0.55)
            )
        )


    # ========================================================
    # debris
    # ========================================================

    else:

        length = np.clip(
            3.0 * g,
            2.0,
            9.0
        )

        angle = float(
            theta[i]
        )

        dx = (
            np.cos(angle)
            * length
        )

        dy = (
            np.sin(angle)
            * length
        )

        a = int(
            115 * alpha
        )

        draw_debris.line(
            (
                u - dx,
                v - dy,
                u + dx,
                v + dy
            ),
            fill=(
                150,
                135,
                105,
                a
            ),
            width=1
        )


# ------------------------------------------------------------
# Slight blur for volumetric / underwater appearance
# ------------------------------------------------------------

suspended_layer = (
    suspended_layer
    .filter(
        ImageFilter.GaussianBlur(
            radius=0.45
        )
    )
)

debris_layer = (
    debris_layer
    .filter(
        ImageFilter.GaussianBlur(
            radius=0.30
        )
    )
)


# ------------------------------------------------------------
# Composite I'_0 + projected media
# ------------------------------------------------------------

final_anchor = anchor.convert(
    "RGBA"
)

final_anchor = Image.alpha_composite(
    final_anchor,
    suspended_layer
)

final_anchor = Image.alpha_composite(
    final_anchor,
    debris_layer
)

final_anchor = Image.alpha_composite(
    final_anchor,
    bubble_layer
)


final_anchor = final_anchor.convert(
    "RGB"
)


# ------------------------------------------------------------
# Save
# ------------------------------------------------------------

final_anchor.save(
    OUTPUT_ANCHOR,
    "PNG"
)

final_anchor.save(
    OUTPUT_PREVIEW,
    "PNG"
)


print()
print("Saved final Appearance Anchor:")
print(OUTPUT_ANCHOR)

print()
print("Preview:")
print(OUTPUT_PREVIEW)

print()
print("APPEARANCE ANCHOR PASSED")
