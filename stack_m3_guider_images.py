### stacking the guider images and looking at the resulting image, rotate the images first based on the first image and then stack them

import numpy as np 
from scipy.ndimage import rotate, gaussian_filter, center_of_mass, shift, label
from tqdm import tqdm
from pathlib import Path
from astropy.io import fits
import astroalign as aa
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from skimage.transform import hough_line, hough_line_peaks, warp
from skimage.feature import canny
from skimage.morphology import skeletonize, dilation, disk
import math

m3_guider_images_df = pd.read_csv("m3_guider_images.csv")
m3_guider_images_df = m3_guider_images_df.sort_values("guider_time")

guider_folder = m3_guider_images_df["guider_folder"]
guider_file = m3_guider_images_df["guider_file"]
guider_times = m3_guider_images_df["guider_time"]

GUIDER_BASE_DIR = Path("../guider_images")

reference_image = None
# num_files = len(m3_guider_images_df)
num_files = 1062

output_dir = Path("m3_rotated_guider_images")
output_dir.mkdir(exist_ok=True)

plots_dir = Path("m3_rotated_guider_images/plots")
plots_dir.mkdir(parents=True, exist_ok=True)

slit_records = []
slit_mask_ref = np.zeros((2160, 2560), dtype=np.float32)
slit_mask_ref[1065:1121, 1272:1282] = 1.0

stack_sum = np.zeros((2160, 2560), dtype=np.float64)
stack_count = 0

ref_spaxel0_x = (1272 + 1282) / 2
ref_spaxel0_y = 1065
ref_spaxel10_x = (1272 + 1282) / 2
ref_spaxel10_y = 1121

print(r"Rotating frames ᕕ( ᐛ )ᕗ ...")
# for index, row in tqdm(m3_guider_images_df.iterrows(), total=num_files):
for index, row in tqdm(m3_guider_images_df.head(num_files).iterrows(), total=num_files):
    file_path = GUIDER_BASE_DIR / row["guider_folder"] / row["guider_file"]
    if not file_path.exists():
        continue
    with fits.open(file_path) as hdul:
        raw_data = hdul[0].data.astype(np.float32)
    if reference_image is None:
        reference_image = raw_data
        aligned_data = raw_data
        slit_mask = slit_mask_ref.astype(bool)
        sp0 = np.array([ref_spaxel0_x, ref_spaxel0_y])
        sp10 = np.array([ref_spaxel10_x, ref_spaxel10_y])
    else:
        try:
            transform, _ = aa.find_transform(raw_data, reference_image)
            aligned_data, _ = aa.register(raw_data, reference_image)
            aligned_data = aligned_data.astype(np.float32)
            slit_mask = warp(
                slit_mask_ref,
                inverse_map=transform.inverse,
                order=0,              
                preserve_range=True,
            ).astype(bool)
            pts_ref = np.array([[ref_spaxel0_x, ref_spaxel0_y], [ref_spaxel10_x, ref_spaxel10_y]])
            pts_raw = transform(pts_ref)
            sp0 = pts_raw[0]
            sp10 = pts_raw[1]
        except Exception as e:
            print(f"Skipping {row['guider_file']}: {e}")
            continue

    fits.PrimaryHDU(aligned_data).writeto(output_dir / f"aligned_{row['guider_file']}", overwrite=True)
    slit_records.append({
        "label": row["guider_file"],
        "mask": slit_mask,
        "sp0": sp0,
        "sp10": sp10
    })
    stack_sum += aligned_data
    stack_count += 1

    pink_overlay = np.zeros((*slit_mask.shape, 4), dtype=np.float32)
    pink_overlay[slit_mask] = [1.0, 0.5, 0.45, 0.6]  # pink, slightly transparent

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, data, title in zip(axes, [raw_data, aligned_data], ["Raw", "Aligned"]):
        ax.imshow(data, origin="lower", cmap="gray", vmin=95, vmax=405)
        ax.set_title(f"{title}: {row['guider_file']}", fontsize=10)
    axes[1].imshow(pink_overlay, origin="lower")
    axes[1].plot(sp0[0],  sp0[1],  "bx", markersize=4, label="spaxel 0")
    axes[1].plot(sp10[0], sp10[1], "rx", markersize=4, label="spaxel 10")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(plots_dir / f"aligned_{row['guider_file'].replace('.fits', '')}.png", dpi=150)
    plt.close()

print(r"Done rotating ✧( ु•⌄• ) ...")
print(r"Plotting (≖ ‿ ≖)✧ ...")

combined = np.any([record["mask"] for record in slit_records], axis=0)

###FOR PERFECT PLOT ###
# all_centers = []
# for record in slit_records:
#     if record["mask"].any():
#         cy, cx = center_of_mass(record["mask"])
#         all_centers.append((cy, cx))
# all_centers = np.array(all_centers)
# target_cy = np.median(all_centers[:, 0])
# target_cx = np.median(all_centers[:, 1])
# print(f"Target center: ({target_cx:.1f}, {target_cy:.1f})")
# # Shift each mask to the common center before combining
# shifted_masks = []
# for record, (cy, cx) in zip(slit_records, all_centers):
#     dy = target_cy - cy
#     dx = target_cx - cx
#     shifted = shift(record["mask"].astype(np.float32), [dy, dx], order=0) > 0.5
#     shifted_masks.append(shifted)
# combined = np.any(shifted_masks, axis=0) 

n = len(slit_records)
ncols = 32
nrows = math.ceil(n / ncols)
fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2, nrows * 2))
axes = axes.flatten()
for i, record in enumerate(slit_records):
    axes[i].imshow(record["mask"], origin="lower", cmap="gray")
    axes[i].set_title(record["label"].replace(".fits", ""), fontsize=5)
    axes[i].axis("off")
for j in range(i + 1, len(axes)):
    axes[j].axis("off")
plt.suptitle("All slit masks", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(plots_dir / "m3_all_slit_masks.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved summary plot with {n} slit masks.")

stack = (stack_sum / stack_count).astype(np.float32)
fits.PrimaryHDU(stack).writeto(output_dir / "mean_stack.fits", overwrite=True)

fig, ax = plt.subplots(figsize=(10, 10))
ax.imshow(stack, origin="lower", cmap="gray", vmin=95, vmax=405)
ax.set_title(f"Mean stack of {stack_count} guider images", fontsize=24) #########
ax.tick_params(axis='both', which='major', labelsize=20)
plt.tight_layout()
plt.savefig(plots_dir / "m3_observing.png", dpi=150)
plt.close()
print(f"Stacked {stack_count} frames.")

plt.figure(figsize=(10, 10))
rgba = np.zeros((*combined.shape, 4), dtype=np.float32)
rgba[combined] = [1.0, 0.5, 0.45, 1.0]
plt.imshow(rgba, origin="lower")
circle = plt.Circle((1400, 1125), radius=200, color="salmon", fill=False, linewidth=1)
plt.gca().add_patch(circle)
plt.title("All slit masks", fontsize=12)
plt.tight_layout()
plt.savefig(plots_dir / "m3_slit_hourglass.png", dpi=150, transparent=True)
plt.close()
print(f"Saved plot with all {n} slit masks.")

fig, ax = plt.subplots(figsize=(10, 10))
ax.imshow(stack, origin="lower", cmap="gray", vmin=95, vmax=405)
# shifted_rgba = shift(rgba, [-50, -50, 0], order=1)
ax.imshow(rgba, origin="lower")
circle = plt.Circle((1278, 1096), radius=206, color="salmon", fill=False, linewidth=2)
ax.add_patch(circle)
# rect = Rectangle((1260, 910), 40, 40, edgecolor="goldenrod", facecolor="none", linewidth=2)
# ax.add_patch(rect)
ax.set_title("M3 Observing", fontsize=24) ##################
ax.tick_params(axis='both', which='major', labelsize=20)
plt.xlim(800, 1750)
plt.ylim(650, 1550)
plt.tight_layout()
plt.savefig(plots_dir / "m3_observing_annotated.png", dpi=150)
plt.close()
print(f"Saved plot for paper.")

centers = []
for record in slit_records:
    if record["mask"].any():
        cy, cx = center_of_mass(record["mask"])
        centers.append((cx, cy))
centers = np.array(centers)
plt.figure(figsize=(8, 6))
plt.scatter(centers[:, 0], centers[:, 1], s=5, alpha=0.5)
plt.xlabel("cx (col)")
plt.ylabel("cy (row)")
plt.title("Slit mask centers across all frames")
plt.savefig(plots_dir / "m3_slit_centers.png", dpi=150)
plt.close()

print("Saving coordinates ...")
slit_coords = []

for record in slit_records:
    if "sp0" not in record:
        continue
        
    slit_coords.append({
        "label":   record["label"],
        "start_x": record["sp0"][0],
        "start_y": record["sp0"][1],
        "end_x":   record["sp10"][0],
        "end_y":   record["sp10"][1],
    })

coords_df = pd.DataFrame(slit_coords)
coords_df.to_csv("m3_slit_coordinates.csv", index=False)
print(f"Saved correctly tilted coordinates for {len(slit_coords)} slit masks.")