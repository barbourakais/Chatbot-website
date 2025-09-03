"""
Create a sample avatar image for testing
"""

import cv2
import numpy as np

def create_sample_avatar():
    """Create a simple sample avatar image"""
    # Create a 300x400 image with white background
    width, height = 300, 400
    img = np.ones((height, width, 3), dtype=np.uint8) * 255
    
    center_x, center_y = width // 2, height // 2
    
    # Draw green polo shirt
    shirt_top = center_y + 50
    shirt_bottom = height - 20
    cv2.rectangle(img, (center_x - 50, shirt_top), (center_x + 50, shirt_bottom), (0, 150, 0), -1)
    
    # Draw shirt collar
    collar_points = np.array([
        [center_x - 20, shirt_top + 10],
        [center_x - 10, shirt_top],
        [center_x, shirt_top + 5],
        [center_x + 10, shirt_top],
        [center_x + 20, shirt_top + 10]
    ], np.int32)
    cv2.fillPoly(img, [collar_points], (0, 150, 0))
    
    # Draw face
    face_radius = 65
    cv2.circle(img, (center_x, center_y), face_radius, (255, 220, 177), -1)
    
    # Draw ears
    cv2.circle(img, (center_x - 65, center_y - 10), 12, (255, 220, 177), -1)
    cv2.circle(img, (center_x + 65, center_y - 10), 12, (255, 220, 177), -1)
    
    # Draw hair
    hair_points = np.array([
        [center_x - 65, center_y - 20],
        [center_x - 50, center_y - 45],
        [center_x - 30, center_y - 55],
        [center_x - 10, center_y - 50],
        [center_x + 10, center_y - 45],
        [center_x + 30, center_y - 50],
        [center_x + 50, center_y - 55],
        [center_x + 65, center_y - 45],
        [center_x + 70, center_y - 25],
        [center_x + 65, center_y - 5],
        [center_x + 60, center_y + 15],
        [center_x + 50, center_y + 25],
        [center_x - 50, center_y + 25],
        [center_x - 60, center_y + 15],
        [center_x - 65, center_y - 5]
    ], np.int32)
    cv2.fillPoly(img, [hair_points], (101, 67, 33))
    
    # Draw eyebrows
    cv2.ellipse(img, (center_x - 25, center_y - 25), (12, 3), 0, 0, 180, (101, 67, 33), 2)
    cv2.ellipse(img, (center_x + 25, center_y - 25), (12, 3), 0, 0, 180, (101, 67, 33), 2)
    
    # Draw eyes
    cv2.circle(img, (center_x - 25, center_y - 15), 6, (0, 0, 0), -1)
    cv2.circle(img, (center_x + 25, center_y - 15), 6, (0, 0, 0), -1)
    
    # Draw closed mouth (smile)
    mouth_y = center_y + 20
    mouth_curve = np.array([
        [center_x - 20, mouth_y],
        [center_x - 15, mouth_y - 3],
        [center_x - 5, mouth_y - 5],
        [center_x, mouth_y - 6],
        [center_x + 5, mouth_y - 5],
        [center_x + 15, mouth_y - 3],
        [center_x + 20, mouth_y]
    ], np.int32)
    cv2.polylines(img, [mouth_curve], False, (0, 0, 0), 3)
    
    return img

if __name__ == "__main__":
    # Create and save the sample avatar
    avatar_img = create_sample_avatar()
    cv2.imwrite("sample_avatar.png", avatar_img)
    print("✅ Sample avatar created: sample_avatar.png")