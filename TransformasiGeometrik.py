# ==========================================================
# PIPELINE TRANSFORMASI GEOMETRIK UNTUK REGISTRASI CITRA
# ==========================================================

import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
import math

# ==========================================================
# 1. LOAD IMAGE
# ==========================================================

img_ref = cv2.imread("Lurus.jpeg")
img_target = cv2.imread("Miring.jpeg")

if img_ref is None:
    print("Gambar Lurus.jpeg tidak ditemukan!")
    exit()

if img_target is None:
    print("Gambar Miring.jpeg tidak ditemukan!")
    exit()

img_ref = cv2.cvtColor(img_ref, cv2.COLOR_BGR2RGB)
img_target = cv2.cvtColor(img_target, cv2.COLOR_BGR2RGB)

h, w = img_ref.shape[:2]

# ==========================================================
# 2. FUNGSI EVALUASI
# ==========================================================

def mse(img1, img2):
    return np.mean((img1.astype("float") - img2.astype("float")) ** 2)

def psnr(img1, img2):
    mse_val = mse(img1, img2)
    if mse_val == 0:
        return 100
    return 10 * math.log10((255**2) / mse_val)

results = {}

# ==========================================================
# 3. TRANSLASI
# ==========================================================

M_trans = np.array([[1, 0, 50],
                    [0, 1, 30]], dtype=np.float32)

start = time.time()
translated = cv2.warpAffine(img_ref, M_trans, (w, h))
time_trans = time.time() - start

results["Translasi"] = (
    mse(img_ref, translated),
    psnr(img_ref, translated),
    time_trans
)

# ==========================================================
# 4. ROTASI
# ==========================================================

M_rot = cv2.getRotationMatrix2D((w/2, h/2), 15, 1.0)

start = time.time()
rotated = cv2.warpAffine(img_ref, M_rot, (w, h))
time_rot = time.time() - start

results["Rotasi"] = (
    mse(img_ref, rotated),
    psnr(img_ref, rotated),
    time_rot
)

# ==========================================================
# 5. SCALING
# ==========================================================

M_scale = cv2.getRotationMatrix2D((w/2, h/2), 0, 2.5)

start = time.time()
scaled = cv2.warpAffine(img_ref, M_scale, (w, h))
time_scale = time.time() - start

results["Scaling"] = (
    mse(img_ref, scaled),
    psnr(img_ref, scaled),
    time_scale
)

# ==========================================================
# 6. TRANSFORMASI AFFINE
# ==========================================================

pts1 = np.float32([[50,50], [200,50], [50,200]])
pts2 = np.float32([[10,100], [200,50], [100,250]])

M_affine = cv2.getAffineTransform(pts1, pts2)

start = time.time()
affine_result = cv2.warpAffine(img_target, M_affine, (w,h))
time_affine = time.time() - start

results["Affine"] = (
    mse(img_ref, affine_result),
    psnr(img_ref, affine_result),
    time_affine
)

# ==========================================================
# 7. TRANSFORMASI PERSPEKTIF + 3 INTERPOLASI
# ==========================================================

pts1 = np.float32([[0,0], [w,0], [w,h], [0,h]])
pts2 = np.float32([[50,50], [w-50,0], [w-20,h-30], [0,h]])

M_persp = cv2.getPerspectiveTransform(pts1, pts2)

interpolations = {
    "Persp_Nearest": cv2.INTER_NEAREST,
    "Persp_Bilinear": cv2.INTER_LINEAR,
    "Persp_Bicubic": cv2.INTER_CUBIC
}

for name, method in interpolations.items():
    start = time.time()
    warped = cv2.warpPerspective(img_target, M_persp, (w,h), flags=method)
    elapsed = time.time() - start
    
    results[name] = (
        mse(img_ref, warped),
        psnr(img_ref, warped),
        elapsed
    )
    
    plt.figure()
    plt.title(name)
    plt.imshow(warped)
    plt.axis("off")

# ==========================================================
# 8. TAMPILKAN SEMUA HASIL TRANSFORMASI DASAR
# ==========================================================

plt.figure(figsize=(12,8))

plt.subplot(2,3,1)
plt.title("Referensi")
plt.imshow(img_ref)
plt.axis("off")

plt.subplot(2,3,2)
plt.title("Translasi")
plt.imshow(translated)
plt.axis("off")

plt.subplot(2,3,3)
plt.title("Rotasi")
plt.imshow(rotated)
plt.axis("off")

plt.subplot(2,3,4)
plt.title("Scaling")
plt.imshow(scaled)
plt.axis("off")

plt.subplot(2,3,5)
plt.title("Affine")
plt.imshow(affine_result)
plt.axis("off")

plt.tight_layout()
plt.show()

# ==========================================================
# 9. CETAK HASIL EVALUASI
# ==========================================================

print("\n=== HASIL EVALUASI SEMUA TRANSFORMASI ===\n")

for k,v in results.items():
    print(k)
    print("MSE  :", v[0])
    print("PSNR :", v[1])
    print("Time :", v[2])
    print()

# ==========================================================
# 10. GRAFIK PERBANDINGAN PSNR
# ==========================================================

labels = list(results.keys())
psnr_vals = [results[k][1] for k in labels]
time_vals = [results[k][2] for k in labels]

plt.figure()
plt.bar(labels, psnr_vals)
plt.xticks(rotation=45)
plt.title("Perbandingan PSNR")
plt.show()

plt.figure()
plt.bar(labels, time_vals)
plt.xticks(rotation=45)
plt.title("Perbandingan Waktu Komputasi")
plt.show()