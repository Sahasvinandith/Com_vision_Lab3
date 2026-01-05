import os
from typing import Optional, Tuple, List

import cv2
import numpy as np


class LaneDetector:
    # Constants
    SOBEL_X_KERNEL = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    SOBEL_Y_KERNEL = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    SLOPE_THRESHOLDS = (-1.5, -0.5, 0.5, 1.5)  # Left low, left high, right low, right high
    HOUGH_PARAMS = {
        'rho': 1,
        'theta': np.pi / 180,
        'threshold': 50,
    }

    def __init__(self, roi_height_ratio: float = 0.7):
        """
        Initialize the LaneDetector.

        :param roi_height_ratio: Ratio of image height to use for ROI (from bottom)
        """
        self.roi_height_ratio = roi_height_ratio

    @staticmethod
    def apply_sobel(image: np.ndarray) -> np.ndarray:
        """Apply Sobel edge detection to the input image."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        sobel_x = cv2.filter2D(gray, cv2.CV_64F, LaneDetector.SOBEL_X_KERNEL)
        sobel_y = cv2.filter2D(gray, cv2.CV_64F, LaneDetector.SOBEL_Y_KERNEL)

        gradient_magnitude = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
        return LaneDetector.normalize_image(gradient_magnitude)

    @staticmethod
    def normalize_image(image: np.ndarray) -> np.ndarray:
        """Normalize image to 8-bit range."""
        return np.uint8(255 * image / np.max(image)) if np.max(image) > 0 else np.zeros_like(image)

    @staticmethod
    def apply_otsu_threshold(image: np.ndarray) -> np.ndarray:
        """Apply Otsu's thresholding to the image."""
        _, binary_image = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary_image

    def detect_lines(self, image: np.ndarray) -> Tuple[Optional[np.ndarray], List[Tuple[int, int]]]:
        """Detect lines in the image using edge detection and Hough transform."""
        height, width = image.shape
        center_x = width // 2
        edge_pixels = []

        for y in range(height):

            # Search left from center
            left_edge = next((x for x in range(center_x, -1, -1) if image[y, x] == 255), None)
            if left_edge:
                edge_pixels.append((left_edge, y))

            # Search right from center
            right_edge = next((x for x in range(center_x, width) if image[y, x] == 255), None)
            if right_edge:
                edge_pixels.append((right_edge, y))

        lines = cv2.HoughLinesP(
            image,
            **self.HOUGH_PARAMS
        )
        return lines, edge_pixels

    def filter_lines_by_slope(self, lines: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Filter lines based on slope to separate left and right lane markers."""
        left_lines = []
        right_lines = []

        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                if x2 == x1:
                    continue  # Avoid division by zero
                slope = (y2 - y1) / (x2 - x1)
                if self.SLOPE_THRESHOLDS[0] < slope < self.SLOPE_THRESHOLDS[1]:
                    left_lines.append(line)
                elif self.SLOPE_THRESHOLDS[2] < slope < self.SLOPE_THRESHOLDS[3]:
                    right_lines.append(line)

        return left_lines, right_lines

    @staticmethod
    def find_best_line(lines: List[np.ndarray]) -> Optional[np.ndarray]:
        """Select the longest line from a list of lines."""
        if not lines:
            return None
        return max(lines, key=lambda line: np.linalg.norm(line[0][:2] - line[0][2:]))

    def analyze_image(self, image: np.ndarray) -> Tuple[np.ndarray, Optional[Tuple[int, int]]]:
        """Process an image to detect lane lines and vanishing point."""
        height, width = image.shape[:2]
        roi_y_start = int(height * (1 - self.roi_height_ratio))

        # Edge detection
        sobel_image = self.apply_sobel(image)
        binary_image = self.apply_otsu_threshold(sobel_image)
        roi_image = binary_image[roi_y_start:, :]

        # Line detection
        lines, _ = self.detect_lines(roi_image)
        left_lines, right_lines = self.filter_lines_by_slope(lines)
        best_left = self.find_best_line(left_lines)
        best_right = self.find_best_line(right_lines)

        # Vanishing point calculation
        vanishing_point = self.calculate_vanishing_point(best_left, best_right, roi_y_start)

        # Draw results
        output_image = image.copy()
        self.draw_extended_lines(output_image, best_left, best_right, roi_y_start, vanishing_point)  # Use draw_extended_lines
        if vanishing_point:
            # Draw a red ring instead of a filled circle
            cv2.circle(output_image, vanishing_point, 10, (0, 0, 255), 2)

        return output_image, vanishing_point

    def calculate_vanishing_point(self, left_line: Optional[np.ndarray],
                                  right_line: Optional[np.ndarray],
                                  roi_y_start: int) -> Optional[Tuple[int, int]]:
        """Calculate the vanishing point from left and right lane lines."""
        if left_line is None or right_line is None:
            return None

        lx1, ly1, lx2, ly2 = left_line[0]
        rx1, ry1, rx2, ry2 = right_line[0]

        # Adjust coordinates for ROI offset
        ly1 += roi_y_start
        ly2 += roi_y_start
        ry1 += roi_y_start
        ry2 += roi_y_start

        # Line equations: a1x + b1y + c1 = 0
        a1 = ly2 - ly1
        b1 = lx1 - lx2
        c1 = lx2 * ly1 - lx1 * ly2

        # Line equations: a2x + b2y + c2 = 0
        a2 = ry2 - ry1
        b2 = rx1 - rx2
        c2 = rx2 * ry1 - rx1 * ry2

        determinant = a1 * b2 - a2 * b1
        if determinant == 0:
            return None

        # Cramer’s Rule
        x = (b1 * c2 - b2 * c1) // determinant
        y = (a2 * c1 - a1 * c2) // determinant
        return int(x), int(y)
    @staticmethod
    def draw_extended_lines(image: np.ndarray,
                            left_line: Optional[np.ndarray],
                            right_line: Optional[np.ndarray],
                            roi_y_start: int,
                            vanishing_point: Optional[Tuple[int, int]]) -> None:
        """Draw detected lines extended to the vanishing point."""
        height, width = image.shape[:2]

        if left_line is not None and vanishing_point is not None:
            x1, y1, x2, y2 = left_line[0]
            y1 += roi_y_start
            y2 += roi_y_start
            # Extend the line to the vanishing point
            x1_extended = vanishing_point[0]
            y1_extended = vanishing_point[1]

            # Calculate the slope and intercept for the extended line
            if x2 - x1 != 0:  # Avoid division by zero
                slope = (y2 - y1) / (x2 - x1)
                intercept = y1 - slope * x1

                # Extend the line to the bottom of the image (y = height)
                x2_extended = int((height - intercept) / slope) if slope != 0 else x2
                y2_extended = height

                cv2.line(image, (x1_extended, y1_extended), (x2_extended, y2_extended), (0, 0, 255), 2) #red color

        if right_line is not None and vanishing_point is not None:
            x1, y1, x2, y2 = right_line[0]
            y1 += roi_y_start
            y2 += roi_y_start
            # Extend the line to the vanishing point
            x1_extended = vanishing_point[0]
            y1_extended = vanishing_point[1]

            # Calculate the slope and intercept for the extended line
            if x2 - x1 != 0:
                slope = (y2-y1) / (x2 - x1)
                intercept = y1 - slope * x1

                #Extend to the bottom of the image.
                x2_extended = int((height - intercept) / slope) if slope != 0 else x2
                y2_extended = height

                cv2.line(image, (x1_extended, y1_extended), (x2_extended, y2_extended), (0, 0, 255), 2) #red color


class VideoProcessor:
    """A class to handle video analyzeing operations."""

    @staticmethod
    def analyze_video_frames(input_folder: str,
                             output_folder: str,
                             file_pattern: str = "{}_%d.bmp") -> None:
        """
        Process all frames in a folder using the LaneDetector.
        
        :param input_folder: Path to input folder with images
        :param output_folder: Path to output folder for analyzed images
        :param file_pattern: Filename pattern with format placeholder
        """
        os.makedirs(output_folder, exist_ok=True)
        detector = LaneDetector()

        for frame_num in range(100):
            input_path = os.path.join(input_folder, file_pattern.format(frame_num))
            output_path = os.path.join(output_folder, f"analyzed_{frame_num}.bmp")

            if not os.path.exists(input_path):
                print(f"File not found: {input_path}")
                continue

            image = cv2.imread(input_path)
            if image is None:
                print(f"Error reading image: {input_path}")
                continue

            analyzed_image, _ = detector.analyze_image(image)
            print(f"Analyzed frame {frame_num}")
            cv2.imwrite(output_path, analyzed_image)

    @staticmethod
    def create_video_from_images(image_folder: str,
                                 output_path: str,
                                 fps: int = 30) -> None:
        """
        Create a video from a sequence of images.
        
        :param image_folder: Folder containing image sequence
        :param output_path: Output video path
        :param fps: Frames per second for output video
        """
        images = sorted([img for img in os.listdir(image_folder) if img.endswith(".bmp")],
                        key=lambda x: int(x.split('_')[-1].split('.')[0]))

        if not images:
            raise FileNotFoundError(f"No images found in {image_folder}")

        first_image = cv2.imread(os.path.join(image_folder, images[0]))
        if first_image is None:
            raise ValueError("Could not read first image")

        height, width = first_image.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        for image_name in images:
            image_path = os.path.join(image_folder, image_name)
            frame = cv2.imread(image_path)
            if frame is not None:
                video.write(frame)

        video.release()


def main():
    """Main function to analyze videos and display results."""
    # Configuration
    CONFIG = {
        'TestVideo_1': {
            'input_folder': 'TestVideo_1',
            'output_folder': 'detected_images_1',
            'output_video': 'output_video_1.mp4',
            'file_pattern': 'Right_{}.bmp'
        },
        'TestVideo_2': {
            'input_folder': 'TestVideo_2',
            'output_folder': 'detected_images_2',
            'output_video': 'output_video_2.mp4',
            'file_pattern': 'Left_{}.bmp'
        }
    }

    # Process both videos
    for video_name, config in CONFIG.items():
        try:
            VideoProcessor.analyze_video_frames(
                config['input_folder'],
                config['output_folder'],
                config['file_pattern']
            )
            VideoProcessor.create_video_from_images(
                config['output_folder'],
                config['output_video']
            )
        except Exception as e:
            print(f"Error analyzeing {video_name}: {str(e)}")

    # Display results
    for video_name, config in CONFIG.items():
        video_path = config['output_video']
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            print(f"Error opening video: {video_path}")
            continue

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            cv2.imshow(f'Processed {video_name}', frame)
            if cv2.waitKey(30) == 27:  # ESC key
                break

        cap.release()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()