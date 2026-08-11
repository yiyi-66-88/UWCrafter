import os
import torch

from depth_anything_3.api import DepthAnything3


ROOT = "/root/autodl-tmp/underwater_ai/UWCrafter"

FRAME_DIR = os.path.join(ROOT, "data", "frames")

MODEL_DIR = os.path.join(
    ROOT,
    "models",
    "DA3-LARGE-1.1"
)

images = [
    os.path.join(FRAME_DIR, "00000.png"),
    os.path.join(FRAME_DIR, "00020.png"),
    os.path.join(FRAME_DIR, "00040.png"),
]


print("========================================")
print("Depth Anything 3 - Offline 3 Frame Test")
print("========================================")

for p in images:
    if not os.path.isfile(p):
        raise FileNotFoundError(
            f"Input image not found: {p}"
        )

if not os.path.isfile(
    os.path.join(MODEL_DIR, "config.json")
):
    raise FileNotFoundError(
        "config.json not found"
    )

if not os.path.isfile(
    os.path.join(MODEL_DIR, "model.safetensors")
):
    raise FileNotFoundError(
        "model.safetensors not found"
    )

print("GPU:", torch.cuda.get_device_name(0))
print("CUDA:", torch.version.cuda)
print("Model:", MODEL_DIR)

print("\nLoading local DA3 model...")

model = DepthAnything3.from_pretrained(
    MODEL_DIR,
    local_files_only=True,
)

model = model.to("cuda")
model.eval()

print("Model loaded successfully.")

print("\nRunning inference...")

with torch.inference_mode():

    prediction = model.inference(
        images,
        ref_view_strategy="middle",
    )


print("\n========================================")
print("DA3 RESULT")
print("========================================")

print("\nprocessed_images:")
print("shape:", prediction.processed_images.shape)
print("dtype:", prediction.processed_images.dtype)

print("\ndepth:")
print("shape:", prediction.depth.shape)
print("dtype:", prediction.depth.dtype)
print("min:", float(prediction.depth.min()))
print("max:", float(prediction.depth.max()))

print("\nconfidence:")
print("shape:", prediction.conf.shape)
print("dtype:", prediction.conf.dtype)
print("min:", float(prediction.conf.min()))
print("max:", float(prediction.conf.max()))

print("\nextrinsics:")
print("shape:", prediction.extrinsics.shape)
print(prediction.extrinsics)

print("\nintrinsics:")
print("shape:", prediction.intrinsics.shape)
print(prediction.intrinsics)

print("\n========================================")
print("TEST PASSED")
print("========================================")