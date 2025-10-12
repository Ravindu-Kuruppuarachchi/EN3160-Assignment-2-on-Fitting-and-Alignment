import cv2 as cv
import numpy as np
from scipy import ndimage
import matplotlib.pyplot as plt

# Read the image - try different possible paths
image_paths = [
    'images/the_berry_farms_sunflower_field.jpeg',
    'the_berry_farms_sunflower_field.jpeg',
    'images/the_berry_farms_sunflower_field.jpg',
    'the_berry_farms_sunflower_field.jpg'
]

im = None
for path in image_paths:
    im = cv.imread(path, cv.IMREAD_REDUCED_COLOR_4)
    if im is not None:
        print(f"Successfully loaded image from: {path}")
        break

if im is None:
    print("ERROR: Could not load image. Please check:")
    print("1. The image file exists")
    print("2. The file path is correct")
    print("3. Try using the full path to the image")
    print("\nPlease upload the image or provide the correct path.")
    raise FileNotFoundError("Image file not found")

gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)

print(f"Image shape: {im.shape}")

# ============================================================================
# EDITABLE PARAMETERS - Adjust these to tune blob detection
# ============================================================================

# 1. SCALE RANGE PARAMETERS
# These control what sizes of blobs (sunflowers) we can detect
sigma_start = 1      # Minimum σ - detects smaller blobs (reduce for tiny flowers)
sigma_end = 6       # Maximum σ - detects larger blobs (increase for bigger flowers)
num_sigma = 20       # Number of scales to test (more = better accuracy, slower)
                     # Relationship: radius ≈ 1.414 * σ
                     # σ=3 → r≈4.2px, σ=30 → r≈42.4px

sigma_values = np.linspace(sigma_start, sigma_end, num_sigma)

print(f"\nσ range: {sigma_start} to {sigma_end}")
print(f"Expected radius range: {np.sqrt(2)*sigma_start:.1f} to {np.sqrt(2)*sigma_end:.1f} pixels")
print(f"Number of scales: {num_sigma}")

# 2. DETECTION THRESHOLD
# Controls sensitivity - lower = more detections (including noise)
threshold = 0.27     # LoG response threshold (typical: 0.005-0.05)
                     # Increase to detect only strong blobs
                     # Decrease to detect weaker/faint blobs

# 3. SPATIAL WINDOW SIZE
# Size of neighborhood for finding local maxima
spatial_window = 3   # Window size in pixels (odd number recommended)
                     # Larger = fewer, more separated detections
                     # Smaller = more detections, may find nearby blobs

# 4. SCALE WINDOW SIZE  
# How many scales to compare for scale-space maxima
scale_window = 3     # Number of adjacent scales to compare
                     # Larger = more robust to scale, fewer detections
                     # Smaller = more scale-specific detections

print(f"Detection threshold: {threshold}")
print(f"Spatial window: {spatial_window}x{spatial_window}")
print(f"Scale window: {scale_window}")

# Normalize image
gray_normalized = gray.astype(np.float32) / 255.0

# Store LoG responses at different scales
log_responses = []

print("\nComputing Laplacian of Gaussian at different scales...")
for i, sigma in enumerate(sigma_values):
    # Apply Gaussian blur
    blurred = ndimage.gaussian_filter(gray_normalized, sigma=sigma)
    
    # Compute Laplacian
    log = ndimage.laplace(blurred)
    
    # Normalize by sigma^2 for scale invariance
    log_normalized = (sigma ** 2) * np.abs(log)
    
    log_responses.append(log_normalized)
    print(f"Scale {i+1}/{num_sigma}: σ = {sigma:.2f}")

# Stack into 3D array (scale-space)
log_stack = np.stack(log_responses, axis=2)

print("\nFinding local maxima in scale-space...")

# Find local maxima
from scipy.ndimage import maximum_filter

# Apply maximum filter in 3D (spatial + scale)
local_max = maximum_filter(log_stack, size=(spatial_window, spatial_window, scale_window))

# Find where the original values equal the local maxima (these are the peaks)
detected_blobs = (log_stack == local_max) & (log_stack > threshold)

# Extract blob coordinates and scales
blob_coords = np.where(detected_blobs)
y_coords = blob_coords[0]
x_coords = blob_coords[1]
scale_indices = blob_coords[2]

# Get corresponding sigma values and radii
blobs = []
for y, x, s_idx in zip(y_coords, x_coords, scale_indices):
    sigma = sigma_values[s_idx]
    # Radius is sqrt(2) * sigma for LoG
    radius = np.sqrt(2) * sigma
    response = log_stack[y, x, s_idx]
    blobs.append((x, y, radius, sigma, response))

print(f"\nDetected {len(blobs)} blobs before filtering")

# Sort blobs by response strength and keep top ones
blobs = sorted(blobs, key=lambda b: b[4], reverse=True)

# Remove overlapping blobs (non-maximum suppression)
def overlap_ratio(blob1, blob2):
    x1, y1, r1 = blob1[0], blob1[1], blob1[2]
    x2, y2, r2 = blob2[0], blob2[1], blob2[2]
    
    distance = np.sqrt((x1 - x2)**2 + (y1 - y2)**2)
    
    if distance < r1 + r2:
        # Calculate overlap
        min_r = min(r1, r2)
        return 1 - (distance / (r1 + r2))
    return 0

filtered_blobs = []
overlap_threshold = 0.5

for blob in blobs:
    is_overlapping = False
    for existing_blob in filtered_blobs:
        if overlap_ratio(blob, existing_blob) > overlap_threshold:
            is_overlapping = True
            break
    
    if not is_overlapping:
        filtered_blobs.append(blob)

print(f"Detected {len(filtered_blobs)} blobs after non-maximum suppression")

# Find largest circles (by radius)
largest_blobs = sorted(filtered_blobs, key=lambda b: b[2], reverse=True)[:10]

print("\n" + "="*60)
print("TOP 10 LARGEST CIRCLES:")
print("="*60)
for i, blob in enumerate(largest_blobs, 1):
    x, y, radius, sigma, response = blob
    print(f"{i}. Center: ({x:.1f}, {y:.1f}), Radius: {radius:.2f}, σ: {sigma:.2f}, Response: {response:.4f}")

# Visualize results
output_img = im.copy()

# Draw all detected circles
for blob in filtered_blobs:
    x, y, radius, sigma, response = blob
    cv.circle(output_img, (int(x), int(y)), int(radius), (0, 255, 0), 1)

# Draw largest circles in red
for i, blob in enumerate(largest_blobs[:5]):
    x, y, radius, sigma, response = blob
    cv.circle(output_img, (int(x), int(y)), int(radius), (0, 0, 255), 1)
    cv.circle(output_img, (int(x), int(y)), 2, (255, 0, 0), -1)

# Display results
plt.figure(figsize=(15, 10))

plt.subplot(2, 2, 1)
plt.imshow(cv.cvtColor(im, cv.COLOR_BGR2RGB))
plt.title('Original Image')
plt.axis('off')

plt.subplot(2, 2, 2)
plt.imshow(cv.cvtColor(output_img, cv.COLOR_BGR2RGB))
plt.title(f'Detected Circles (Green: All {len(filtered_blobs)}, Red: Top 5 Largest)')
plt.axis('off')

plt.subplot(2, 2, 3)
plt.imshow(gray, cmap='gray')
plt.title('Grayscale Image')
plt.axis('off')

plt.subplot(2, 2, 4)
# Show LoG response at middle scale
mid_scale = len(sigma_values) // 2
plt.imshow(log_responses[mid_scale], cmap='hot')
plt.title(f'LoG Response at σ = {sigma_values[mid_scale]:.2f}')
plt.colorbar()
plt.axis('off')

plt.tight_layout()
plt.savefig('sunflower_blob_detection_results.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n" + "="*60)
print("SUMMARY:")
print("="*60)
print(f"σ range used: {sigma_start} to {sigma_end}")
print(f"Number of scales: {num_sigma}")
print(f"Total circles detected: {len(filtered_blobs)}")
print(f"\nLargest circle:")
if largest_blobs:
    x, y, radius, sigma, response = largest_blobs[0]
    print(f"  Center: ({x:.1f}, {y:.1f})")
    print(f"  Radius: {radius:.2f} pixels")
    print(f"  σ: {sigma:.2f}")
    print(f"  Response: {response:.4f}")
print("\nResults saved to: sunflower_blob_detection_results.png")