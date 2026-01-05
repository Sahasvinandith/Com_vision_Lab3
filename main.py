import os
import cv2
import numpy as np
from typing import Optional, Tuple, List

class LaneDetector:
    """
    Implements model-based lane detection using horizontal scanline search
    and Hough Transform as specified in the assignment constraints.
    """
    
    # Constants derived from assignment constraints
    SOBEL_X_KERNEL = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    SOBEL_Y_KERNEL = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    
    # Slope constraints: Left (-1.5 to -0.5), Right (0.5 to 1.5)
    SLOPE_THRESHOLDS = (-1.5, -0.5, 0.5, 1.5) 
    
    HOUGH_PARAMS = {
        'rho': 1,
        'theta': np.pi / 180,
        'threshold': 30,        # Lower threshold as we have fewer, cleaner points
        'minLineLength': 20,
        'maxLineGap': 100
    }

    def __init__(self, roi_height_ratio: float = 0.6):
        self.roi_height_ratio = roi_height_ratio

    def apply_sobel(self, image: np.ndarray) -> np.ndarray:
        """
        Step 1 & 2: Grayscale and Sobel Edge Detection.
        Calculates gradient magnitude: G = sqrt(Gx^2 + Gy^2)
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # distinct conversion to float for precision during convolution
        sobel_x = cv2.filter2D(gray, cv2.CV_64F, self.SOBEL_X_KERNEL)
        sobel_y = cv2.filter2D(gray, cv2.CV_64F, self.SOBEL_Y_KERNEL)

        magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        
        # Normalize to 0-255
        if np.max(magnitude) > 0:
            magnitude = np.uint8(255 * magnitude / np.max(magnitude))
        else:
            magnitude = np.uint8(magnitude)
            
        return magnitude

    def get_horizontal_scan_mask(self, binary_image: np.ndarray) -> np.ndarray:
        """
        Step 3: Horizontal Scan from Vehicle Center.
        
        Searches for the FIRST edge pixel to the left and right of the center 
        for each scanline. Returns a mask containing ONLY these pixels.
        """
        height, width = binary_image.shape
        center_x = width // 2
        
        # Create a black mask to store only the detected lane markers
        scan_mask = np.zeros_like(binary_image)

        for y in range(height):
            # 1. Search Left (Center -> 0)
            # We look for the first pixel where binary_image[y, x] == 255
            row_left = binary_image[y, 0:center_x][::-1] # Reverse to search from center outward
            left_indices = np.where(row_left > 0)[0]
            
            if len(left_indices) > 0:
                # The index is relative to the reversed array
                found_x = center_x - 1 - left_indices[0]
                scan_mask[y, found_x] = 255

            # 2. Search Right (Center -> Width)
            row_right = binary_image[y, center_x:width]
            right_indices = np.where(row_right > 0)[0]
            
            if len(right_indices) > 0:
                found_x = center_x + right_indices[0]
                scan_mask[y, found_x] = 255
                
        return scan_mask

    def filter_lines_by_slope(self, lines: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Step 4 (Part B): Separate lines based on slope constraints.
        Left: -1.5 < m < -0.5
        Right: 0.5 < m < 1.5
        """
        left_lines = []
        right_lines = []

        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                if x2 - x1 == 0: 
                    continue # Ignore vertical lines (infinite slope)
                
                slope = (y2 - y1) / (x2 - x1)
                
                if self.SLOPE_THRESHOLDS[0] < slope < self.SLOPE_THRESHOLDS[1]:
                    left_lines.append(line)
                elif self.SLOPE_THRESHOLDS[2] < slope < self.SLOPE_THRESHOLDS[3]:
                    right_lines.append(line)
                    
        return left_lines, right_lines

    def find_best_line(self, lines: List[np.ndarray], height: int) -> Optional[np.ndarray]:
        """
        Selects the best line candidate.
        Heuristic: Choose the longest line segment.
        """
        if not lines:
            return None
        # Euclidean distance between endpoints
        return max(lines, key=lambda l: np.linalg.norm(l[0][:2] - l[0][2:]))

    def calculate_vanishing_point(self, left_line, right_line) -> Optional[Tuple[int, int]]:
        """
        Step 5: Calculate intersection of two lines using determinants (Cramer's Rule).
        Line equation: ax + by + c = 0
        """
        if left_line is None or right_line is None:
            return None

        # Extract coordinates
        x1, y1, x2, y2 = left_line[0]
        x3, y3, x4, y4 = right_line[0]

        # Form standard line equation coefficients
        # Line 1 (Left)
        a1 = y1 - y2
        b1 = x2 - x1
        c1 = x1*y2 - x2*y1

        # Line 2 (Right)
        a2 = y3 - y4
        b2 = x4 - x3
        c2 = x3*y4 - x4*y3

        # Determinant
        det = a1 * b2 - a2 * b1
        
        if det == 0:
            return None # Parallel lines

        # Intersection
        px = (b1 * c2 - b2 * c1) / det
        py = (c1 * a2 - c2 * a1) / det
        
        return int(px), int(py)

    def process_frame(self, image: np.ndarray) -> np.ndarray:
        """
        Main pipeline execution.
        """
        height, width = image.shape[:2]
        
        # 0. Define ROI (Region of Interest)
        roi_y = int(height * (1 - self.roi_height_ratio))
        roi = image[roi_y:, :]
        
        # 1 & 2. Grayscale + Sobel + Otsu Threshold
        grad_mag = self.apply_sobel(roi)
        _, binary = cv2.threshold(grad_mag, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # 3. Horizontal Scan (The Critical Assignment Step)
        # We perform Hough Transform ONLY on the pixels found by the scan
        scanned_edges = self.get_horizontal_scan_mask(binary)
        
        # 4. Hough Transform
        lines = cv2.HoughLinesP(scanned_edges, **self.HOUGH_PARAMS)
        
        # Filter and select best lines
        left_lines, right_lines = self.filter_lines_by_slope(lines)
        
        # Adjust coordinates back to full image space (add roi_y offset)
        best_left = self.offset_line(self.find_best_line(left_lines, height), 0, roi_y)
        best_right = self.offset_line(self.find_best_line(right_lines, height), 0, roi_y)
        
        # 5. Vanishing Point & Visualization
        vp = self.calculate_vanishing_point(best_left, best_right)
        
        output = image.copy()
        self.draw_results(output, best_left, best_right, vp)
        
        # Debug: Show the scanned mask in top-left (optional, good for report)
        thumb = cv2.resize(scanned_edges, (0,0), fx=0.25, fy=0.25)
        output[0:thumb.shape[0], 0:thumb.shape[1]] = cv2.cvtColor(thumb, cv2.COLOR_GRAY2BGR)
        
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
        
        # Draw Vanishing Point
        if vp:
            cv2.circle(img, vp, 8, (0, 0, 255), 2)  # Red circle
        
        # Draw Lines (Extended)
        for line in [left, right]:
            if line is not None and vp is not None:
                x, y = line[0][0], line[0][1]
                cv2.line(img, (x, y), vp, (0, 0, 255), 2) # To VP
                
                # Extend to bottom
                if (vp[1] - y) != 0:
                    slope = (vp[0] - x) / (vp[1] - y)
                    x_bottom = int(x + slope * (height - y))
                    cv2.line(img, (x, y), (x_bottom, height), (0, 0, 255), 2)

# --- Usage Example ---
if __name__ == "__main__":
    # Example usage structure matching the assignment's needs
    # Ensure 'TestVideo_1' folder exists with .bmp files
    
    detector = LaneDetector()
    
    # Process a single test image to verify
    test_img_path = "TestVideo_1/Right_0.bmp" # Update as needed
    if os.path.exists(test_img_path):
        frame = cv2.imread(test_img_path)
        result = detector.process_frame(frame)
        cv2.imshow("Lane Detection", result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("Test image not found. Please verify paths.")