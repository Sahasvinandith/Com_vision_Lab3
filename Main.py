import os
import cv2
import numpy as np
import re
from typing import Optional, Tuple, List

class LaneDetector:
    SOBEL_X_KERNEL = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    SOBEL_Y_KERNEL = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    SLOPE_THRESHOLDS = (-1.5, -0.5, 0.5, 1.5) 
    HOUGH_PARAMS = {'rho': 1, 'theta': np.pi / 180, 'threshold': 30, 'minLineLength': 20, 'maxLineGap': 100}

    def __init__(self, roi_height_ratio: float = 0.6):
        self.roi_height_ratio = roi_height_ratio

    def apply_sobel(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3: gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else: gray = image
        sobel_x = cv2.filter2D(gray, cv2.CV_64F, self.SOBEL_X_KERNEL)
        sobel_y = cv2.filter2D(gray, cv2.CV_64F, self.SOBEL_Y_KERNEL)
        magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        if np.max(magnitude) > 0: magnitude = np.uint8(255 * magnitude / np.max(magnitude))
        else: magnitude = np.uint8(magnitude)
        return magnitude

    def get_horizontal_scan_mask(self, binary_image: np.ndarray) -> np.ndarray:
        height, width = binary_image.shape
        center_x = width // 2
        scan_mask = np.zeros_like(binary_image)
        for y in range(height):
            row_left = binary_image[y, 0:center_x][::-1]
            left_indices = np.where(row_left > 0)[0]
            if len(left_indices) > 0:
                found_x = center_x - 1 - left_indices[0]
                scan_mask[y, found_x] = 255
            row_right = binary_image[y, center_x:width]
            right_indices = np.where(row_right > 0)[0]
            if len(right_indices) > 0:
                found_x = center_x + right_indices[0]
                scan_mask[y, found_x] = 255
        return scan_mask

    def filter_lines_by_slope(self, lines: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        left_lines, right_lines = [], []
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                if x2 - x1 == 0: continue
                slope = (y2 - y1) / (x2 - x1)
                if self.SLOPE_THRESHOLDS[0] < slope < self.SLOPE_THRESHOLDS[1]: #check the slope thresholds
                    left_lines.append(line)
                elif self.SLOPE_THRESHOLDS[2] < slope < self.SLOPE_THRESHOLDS[3]:
                    right_lines.append(line)
        return left_lines, right_lines

    def find_best_line(self, lines: List[np.ndarray], height: int) -> Optional[np.ndarray]:
        if not lines: return None
        return max(lines, key=lambda l: np.linalg.norm(l[0][:2] - l[0][2:]))#find the longest line
    

    def calculate_vanishing_point(self, left_line, right_line) -> Optional[Tuple[int, int]]:
        if left_line is None or right_line is None: return None
        x1, y1, x2, y2 = left_line[0]
        x3, y3, x4, y4 = right_line[0]
        a1, b1, c1 = y1 - y2, x2 - x1, x1*y2 - x2*y1 #use cramer's rule to find intersection 
        a2, b2, c2 = y3 - y4, x4 - x3, x3*y4 - x4*y3
        det = a1 * b2 - a2 * b1
        if det == 0: return None
        px = (b1 * c2 - b2 * c1) / det
        py = (c1 * a2 - c2 * a1) / det
        return int(px), int(py)

    def process_frame(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        roi_y = int(height * (1 - self.roi_height_ratio))
        roi = image[roi_y:, :]
        grad_mag = self.apply_sobel(roi)
        _, binary = cv2.threshold(grad_mag, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)#appy the sobel and otsu to get clean edges
        scanned_edges = self.get_horizontal_scan_mask(binary)
        lines = cv2.HoughLinesP(scanned_edges, **self.HOUGH_PARAMS)
        left_lines, right_lines = self.filter_lines_by_slope(lines)
        best_left = self.offset_line(self.find_best_line(left_lines, height), 0, roi_y)
        best_right = self.offset_line(self.find_best_line(right_lines, height), 0, roi_y)
        vp = self.calculate_vanishing_point(best_left, best_right)
        output = image.copy()
        self.draw_results(output, best_left, best_right, vp)
        return output
    

    @staticmethod
    def offset_line(line, x_off, y_off):
        if line is None: return None
        l = line.copy()
        l[0][0] += x_off; l[0][1] += y_off
        l[0][2] += x_off; l[0][3] += y_off
        return l

    def draw_results(self, img, left, right, vp):
        height = img.shape[0]
        if vp: cv2.circle(img, vp, 8, (0, 0, 255), 2)
        for line in [left, right]:
            if line is not None and vp is not None:
                x, y = line[0][0], line[0][1]
                cv2.line(img, (x, y), vp, (0, 0, 255), 2)
                if (vp[1] - y) != 0:
                    slope = (vp[0] - x) / (vp[1] - y)
                    x_bottom = int(x + slope * (height - y))
                    cv2.line(img, (x, y), (x_bottom, height), (0, 0, 255), 2)

# --- Video Processing Logic ---

def numerical_sort(value):
    """
    Helper to sort filenames numerically (e.g., Left_2.bmp before Left_10.bmp)
    """
    numbers = re.findall(r'\d+', value)
    return int(numbers[0]) if numbers else -1

def process_video_folder(input_folder, output_video_path, fps=10):
    print(f"Processing folder: {input_folder}")
    
    # 1. Collect and Sort Images
    images = [img for img in os.listdir(input_folder) if img.endswith(".bmp")]
    if not images:
        print("No .bmp images found!")
        return

    # Sort numerically so the video plays in order
    images.sort(key=numerical_sort)
    
    # 2. Setup Video Writer
    first_frame = cv2.imread(os.path.join(input_folder, images[0]))
    height, width, layers = first_frame.shape
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # 'mp4v' for .mp4, 'XVID' for .avi
    video = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    
    detector = LaneDetector()
    
    # 3. Process Each Frame
    count = 0
    total = len(images)
    
    for image_name in images:
        path = os.path.join(input_folder, image_name)
        frame = cv2.imread(path)
        
        if frame is None:
            continue
            
        # Run detection
        processed_frame = detector.process_frame(frame)
        
        # Write to video
        video.write(processed_frame)
        
        count += 1
        print(f"Processed frame {count}/{total}: {image_name}", end='\r')

    video.release()
    print(f"\nDone! Video saved to {output_video_path}")

if __name__ == "__main__":
    INPUT_DIR = "TestVideo_2" 
    OUTPUT_FILE = "lane_detection_output_2.mp4"
    
    if os.path.exists(INPUT_DIR):
        process_video_folder(INPUT_DIR, OUTPUT_FILE, fps=15)
    else:
        print(f"Error: Directory '{INPUT_DIR}' not found.")