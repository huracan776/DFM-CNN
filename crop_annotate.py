import cv2
import numpy as np
import os

# Create a folder to save particle images
output_dir = 'particle_images'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
coordinate_file = f'{output_dir}_coordinates.txt'  # File to save coordinates
coordinates = []  # Store location information of all particles

# Read the image
image_path = 'sample/1.tif'
image = cv2.imread(image_path)

# Create a copy of the image for annotation
annotated_image = image.copy()

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Enhance contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
enhanced_gray = clahe.apply(gray)

# Apply adaptive threshold segmentation
thresh = cv2.adaptiveThreshold(enhanced_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                               cv2.THRESH_BINARY_INV, 11, 2)

# Find contours
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Filter contours based on area within a specified range
filtered_contours = []
min_area = 15  # Lower minimum area threshold to include dim particles
max_area = 2000  # Maximum area threshold
for contour in contours:
    area = cv2.contourArea(contour)
    if min_area <= area <= max_area:
        filtered_contours.append(contour)

# Define Non-Maximum Suppression (NMS) function
def non_max_suppression(boxes, overlap_thresh=0.2):
    if len(boxes) == 0:
        return []

    boxes = np.array(boxes)
    pick = []
    x1 = boxes[:,0]
    y1 = boxes[:,1]
    x2 = boxes[:,2]
    y2 = boxes[:,3]

    area = (x2 - x1 + 1) * (y2 - y1 + 1)
    idxs = np.argsort(y2)

    while len(idxs) > 0:
        last = len(idxs) - 1
        i = idxs[last]
        pick.append(i)

        xx1 = np.maximum(x1[i], x1[idxs[:last]])
        yy1 = np.maximum(y1[i], y1[idxs[:last]])
        xx2 = np.minimum(x2[i], x2[idxs[:last]])
        yy2 = np.minimum(y2[i], y2[idxs[:last]])

        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)

        overlap = (w * h) / area[idxs[:last]]

        idxs = np.delete(idxs, np.concatenate(([last], np.where(overlap > overlap_thresh)[0])))

    return boxes[pick].astype("int")

# Extract and save each nanoparticle image, applying NMS
particle_size = (96, 96)  # Standard size
boxes = []

for i, contour in enumerate(filtered_contours):
    x, y, w, h = cv2.boundingRect(contour)
    boxes.append([x, y, x + w, y + h])

# Apply NMS to remove overlapping boxes
filtered_boxes = non_max_suppression(boxes, overlap_thresh=0.3)

for i, (x1, y1, x2, y2) in enumerate(filtered_boxes):
    # Record the bounding box of the particle and save it in the coordinate file
    x_center = (x1 + (x2 - x1) / 2) / image.shape[1]
    y_center = (y1 + (y2 - y1) / 2) / image.shape[0]
    width = (x2 - x1) / image.shape[1]
    height = (y2 - y1) / image.shape[0]
    coordinates.append(f"{i} {x_center} {y_center} {width} {height}\n")

    # Extract the image region with a margin
    particle_img = image[max(0, y1-5):min(image.shape[0], y2+5), max(0, x1-5):min(image.shape[1], x2+5)]
    particle_img_resized = cv2.resize(particle_img, particle_size)
    cv2.imwrite(os.path.join(output_dir, f'100particle_{i}.png'), particle_img_resized)

    # Draw bounding box and index on the annotated image
    cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(annotated_image, str(i), (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

# Save all particle coordinates to file
with open(coordinate_file, 'w') as f:
    f.writelines(coordinates)

# Save the annotated original image in PNG format
annotated_image_path = f'{output_dir}_annotated.png'
cv2.imwrite(annotated_image_path, annotated_image)

print(f'Total particles extracted: {len(filtered_boxes)}')
print(f'Annotated image saved as {annotated_image_path}')
