import cv2
import numpy as np
import base64
import json
import logging
from io import BytesIO
from PIL import Image
import os
from sklearn.metrics.pairwise import cosine_similarity
import threading
from concurrent.futures import ThreadPoolExecutor
import time

class FaceRecognitionService:
    def __init__(self):
        # Initialize face detector using OpenCV's pre-trained models
        try:
            # Use built-in cascade file paths
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            if self.face_cascade.empty():
                raise Exception("Could not load frontal face cascade")
                
            # Cache for face encodings to improve performance
            self.encoding_cache = {}
            self.cache_lock = threading.Lock()
            
            # Thread pool for parallel face matching
            self.executor = ThreadPoolExecutor(max_workers=4)
            
            logging.info("Face recognition service initialized successfully")
            
        except Exception as e:
            logging.error(f"Face recognition initialization error: {e}")
            raise

    def extract_face_from_image(self, image_data):
        """Extract face from base64 image data"""
        try:
            # Decode base64 image
            if ',' in image_data:
                image_data = image_data.split(',')[1]
            
            image_bytes = base64.b64decode(image_data)
            image = Image.open(BytesIO(image_bytes))
            
            # Convert to OpenCV format - ensure proper data types
            cv_image = np.array(image)
            if len(cv_image.shape) == 3:
                cv_image = cv2.cvtColor(cv_image, cv2.COLOR_RGB2BGR)
            
            gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
            
            # Ensure proper data type
            gray = np.uint8(gray)
            
            # Apply histogram equalization for better detection
            gray = cv2.equalizeHist(gray.astype(np.uint8))
            
            # Multi-scale face detection for mobile-quality accuracy
            faces = []
            
            # Try multiple scale factors for better detection
            scale_factors = [1.05, 1.1, 1.15, 1.2]
            neighbor_values = [3, 4, 5, 6]
            
            for scale_factor in scale_factors:
                for min_neighbors in neighbor_values:
                    detected_faces = self.face_cascade.detectMultiScale(
                        gray,
                        scaleFactor=scale_factor,
                        minNeighbors=min_neighbors,
                        minSize=(50, 50),
                        maxSize=(400, 400),
                        flags=cv2.CASCADE_SCALE_IMAGE
                    )
                    if len(detected_faces) > 0:
                        faces = detected_faces
                        break
                if len(faces) > 0:
                    break
            
            if len(faces) == 0:
                return None, "No face detected. Please ensure good lighting and face is clearly visible"
            
            if len(faces) > 1:
                # Select the largest face
                largest_face = max(faces, key=lambda face: face[2] * face[3])
                faces = [largest_face]
            
            # Extract the face
            (x, y, w, h) = faces[0]
            
            # Add padding around face
            padding = 20
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(gray.shape[1] - x, w + 2 * padding)
            h = min(gray.shape[0] - y, h + 2 * padding)
            
            face_roi = gray[y:y+h, x:x+w]
            
            # Resize to standard size
            face_roi = cv2.resize(face_roi, (100, 100))
            
            # Extract advanced features
            face_encoding = self._extract_advanced_features(face_roi)
            
            return face_encoding, "Face detected and processed successfully"
            
        except Exception as e:
            logging.error(f"Face extraction error: {e}")
            return None, f"Error processing image: {str(e)}"
    
    def _extract_advanced_features(self, face_image):
        """Extract mobile-quality features from face image for 3500+ users"""
        try:
            features = []
            
            # Ensure proper data type and size
            face_image = np.uint8(face_image)
            face_resized = cv2.resize(face_image, (128, 128))  # Larger size for better features
            
            # 1. Local Binary Patterns (LBP) - excellent for face recognition
            def compute_lbp(image, radius=3, n_points=24):
                lbp = np.zeros_like(image)
                for i in range(radius, image.shape[0] - radius):
                    for j in range(radius, image.shape[1] - radius):
                        center = image[i, j]
                        binary_string = ""
                        for k in range(n_points):
                            angle = 2 * np.pi * k / n_points
                            x = int(i + radius * np.cos(angle))
                            y = int(j + radius * np.sin(angle))
                            if 0 <= x < image.shape[0] and 0 <= y < image.shape[1]:
                                if image[x, y] >= center:
                                    binary_string += "1"
                                else:
                                    binary_string += "0"
                        # Ensure LBP values are within uint8 range
                        if len(binary_string) == n_points:
                            lbp_val = int(binary_string, 2)
                            lbp[i, j] = min(lbp_val, 255)  # Clip to uint8 max
                        else:
                            lbp[i, j] = 0
                return lbp
            
            lbp = compute_lbp(face_resized)
            lbp_hist, _ = np.histogram(lbp.flatten(), bins=256, range=(0, 256))
            lbp_hist = lbp_hist.astype(float)
            lbp_hist /= (lbp_hist.sum() + 1e-7)  # Normalize
            features.extend(lbp_hist.tolist())
            
            # 2. Histogram of Oriented Gradients (HOG) features
            # Compute gradients
            grad_x = cv2.Sobel(face_resized, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(face_resized, cv2.CV_64F, 0, 1, ksize=3)
            
            # Calculate magnitude and angle
            magnitude = np.sqrt(grad_x**2 + grad_y**2)
            angle = np.arctan2(grad_y, grad_x) * 180 / np.pi
            angle[angle < 0] += 180  # Convert to 0-180 range
            
            # Create HOG descriptor
            cell_size = 8
            bin_size = 20
            n_bins = 180 // bin_size
            
            hog_features = []
            for i in range(0, face_resized.shape[0] - cell_size, cell_size):
                for j in range(0, face_resized.shape[1] - cell_size, cell_size):
                    cell_mag = magnitude[i:i+cell_size, j:j+cell_size]
                    cell_angle = angle[i:i+cell_size, j:j+cell_size]
                    
                    hist, _ = np.histogram(cell_angle, bins=n_bins, range=(0, 180), weights=cell_mag)
                    hist = hist.astype(float)
                    hist /= (np.linalg.norm(hist) + 1e-7)
                    hog_features.extend(hist.tolist())
            
            features.extend(hog_features)
            
            # 3. Enhanced regional analysis
            regions = [
                face_resized[0:64, 0:64],        # Top-left
                face_resized[0:64, 64:128],      # Top-right  
                face_resized[64:128, 0:64],      # Bottom-left
                face_resized[64:128, 64:128],    # Bottom-right
                face_resized[32:96, 32:96],      # Center
                face_resized[16:48, 40:88],      # Eye region
                face_resized[80:112, 40:88],     # Mouth region
            ]
            
            for region in regions:
                if region.size > 0:
                    # Statistical features - ensure proper data types and ranges
                    mean_val = float(np.clip(np.mean(region), 0, 255))
                    std_val = float(np.clip(np.std(region), 0, 127))  # Reduced range for stability
                    var_val = float(np.clip(np.var(region), 0, 16383))  # Reduced variance range
                    
                    features.extend([mean_val, std_val, var_val])
                    
                    # Histogram
                    hist, _ = np.histogram(region.flatten(), bins=32, range=(0, 256))
                    hist = hist.astype(float)
                    hist /= (hist.sum() + 1e-7)
                    features.extend(hist.tolist())
            
            # 4. Frequency domain features using DCT
            face_float = face_resized.astype(np.float32)
            dct = cv2.dct(face_float)
            dct_features = dct[:16, :16].flatten()  # Take top-left coefficients
            dct_features = np.clip(dct_features, -255, 255)  # Clip to valid range
            dct_features = (dct_features - np.mean(dct_features)) / (np.std(dct_features) + 1e-7)
            features.extend(dct_features.tolist())
            
            return np.array(features)
            
        except Exception as e:
            logging.error(f"Feature extraction error: {e}")
            # Fallback to simple features
            return self._extract_simple_features(face_image)
    
    def _extract_simple_features(self, face_image):
        """Fallback simple feature extraction"""
        try:
            features = []
            
            # Ensure proper data type
            face_image = np.uint8(face_image)
            
            # 1. Raw pixel intensities (normalized)
            normalized_pixels = face_image.flatten() / 255.0
            features.extend(normalized_pixels.tolist())
            
            # 2. Histogram features
            hist = cv2.calcHist([face_image.astype(np.uint8)], [0], None, [256], [0, 256])
            hist_normalized = cv2.normalize(hist, hist).flatten()
            features.extend(hist_normalized.tolist())
            
            return np.array(features, dtype=np.float32)
            
        except Exception as e:
            logging.error(f"Simple feature extraction error: {e}")
            return np.zeros(1000, dtype=np.float32)  # Return default features
    
    def compare_faces(self, face_encoding1, face_encoding2):
        """Compare two face encodings using cosine similarity"""
        try:
            if face_encoding1 is None or face_encoding2 is None:
                return False, 0.0
            
            # Ensure both encodings are numpy arrays
            if not isinstance(face_encoding1, np.ndarray):
                face_encoding1 = np.array(face_encoding1, dtype=np.float32)
            if not isinstance(face_encoding2, np.ndarray):
                face_encoding2 = np.array(face_encoding2, dtype=np.float32)
            
            # Reshape for cosine similarity
            face_encoding1 = face_encoding1.reshape(1, -1)
            face_encoding2 = face_encoding2.reshape(1, -1)
            
            # Calculate cosine similarity
            similarity = cosine_similarity(face_encoding1, face_encoding2)[0][0]
            
            # Convert similarity to confidence percentage
            confidence = float(similarity)
            
            # Determine if it's a match (88% threshold for balanced accuracy)
            is_match = confidence > 0.88
            
            return is_match, confidence
            
        except Exception as e:
            logging.error(f"Face comparison error: {e}")
            return False, 0.0
    
    def find_best_match_parallel(self, face_encoding, candidate_encodings, user_ids, threshold=0.88):
        """Find best match using parallel processing for large datasets"""
        try:
            if not candidate_encodings:
                return None, 0.0, None
            
            # For datasets up to 2500 faces, use parallel processing
            def compare_single(idx):
                try:
                    stored_encoding = candidate_encodings[idx]
                    user_id = user_ids[idx]
                    
                    # Convert stored encoding to numpy array
                    if isinstance(stored_encoding, str):
                        stored_array = json.loads(stored_encoding)
                    else:
                        stored_array = stored_encoding
                    
                    is_match, confidence = self.compare_faces(face_encoding, stored_array)
                    return idx, confidence, user_id
                except Exception as e:
                    logging.error(f"Error comparing with user ID {user_ids[idx] if idx < len(user_ids) else 'unknown'}: {e}")
                    return idx, 0.0, user_ids[idx] if idx < len(user_ids) else None
            
            # Use thread pool for parallel comparison
            futures = []
            for idx in range(len(candidate_encodings)):
                future = self.executor.submit(compare_single, idx)
                futures.append(future)
            
            # Collect results with strict matching
            best_match_idx = None
            highest_confidence = 0.0
            best_user_id = None
            
            for future in futures:
                try:
                    idx, confidence, user_id = future.result(timeout=5)  # 5 second timeout per comparison
                    # Only consider matches above the strict threshold
                    if confidence >= threshold and confidence > highest_confidence:
                        highest_confidence = confidence
                        best_match_idx = idx
                        best_user_id = user_id
                except Exception as e:
                    logging.error(f"Comparison timeout or error: {e}")
                    continue
            
            # Return only if confidence meets strict threshold
            if highest_confidence >= threshold:
                return best_match_idx, highest_confidence, best_user_id
            else:
                return None, highest_confidence, None
            
        except Exception as e:
            logging.error(f"Parallel matching error: {e}")
            return None, 0.0, None
    
    def save_face_photo(self, image_data, username):
        """Save face photo to static directory"""
        try:
            # Create photos directory if it doesn't exist
            photos_dir = os.path.join('static', 'photos')
            os.makedirs(photos_dir, exist_ok=True)
            
            # Decode base64 image
            if ',' in image_data:
                image_data = image_data.split(',')[1]
            
            image_bytes = base64.b64decode(image_data)
            image = Image.open(BytesIO(image_bytes))
            
            # Convert to RGB if necessary
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Save image
            photo_path = os.path.join(photos_dir, f"{username}.jpg")
            image.save(photo_path, 'JPEG', quality=90)
            
            return photo_path, "Photo saved successfully"
            
        except Exception as e:
            logging.error(f"Photo save error: {e}")
            return None, f"Error saving photo: {str(e)}"

# Global instance
face_service = FaceRecognitionService()