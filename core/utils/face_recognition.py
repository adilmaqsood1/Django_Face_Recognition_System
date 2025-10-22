"""
Face recognition utilities for the Django attendance system.
Integrates functionality from the original face recognition files.
"""

import cv2
import dlib
import numpy as np
import pandas as pd
import os
import pickle
from datetime import datetime
from django.conf import settings
from django.core.files.storage import default_storage
from django.core.files.base import ContentFile
import logging

logger = logging.getLogger(__name__)

class FaceRecognitionSystem:
    """Main face recognition system class"""
    
    def __init__(self):
        self.detector = None
        self.predictor = None
        self.face_rec_model = None
        self.known_faces = {}
        self.known_names = []
        self.tolerance = 0.6
        self.initialize_models()
    
    def initialize_models(self):
        """Initialize dlib models for face detection and recognition"""
        try:
            # Initialize face detector
            self.detector = dlib.get_frontal_face_detector()
            
            # Initialize shape predictor
            predictor_path = os.path.join(settings.DLIB_DATA_DIR, 'shape_predictor_68_face_landmarks.dat')
            if os.path.exists(predictor_path):
                self.predictor = dlib.shape_predictor(predictor_path)
            else:
                logger.warning(f"Shape predictor not found at {predictor_path}")
            
            # Initialize face recognition model
            face_rec_path = os.path.join(settings.DLIB_DATA_DIR, 'dlib_face_recognition_resnet_model_v1.dat')
            if os.path.exists(face_rec_path):
                self.face_rec_model = dlib.face_recognition_model_v1(face_rec_path)
            else:
                logger.warning(f"Face recognition model not found at {face_rec_path}")
            
            logger.info("Face recognition models initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing face recognition models: {e}")
    
    def extract_face_encoding(self, image_path):
        """Extract face encoding from an image file"""
        try:
            # Read image
            image = cv2.imread(image_path)
            if image is None:
                logger.error(f"Could not read image: {image_path}")
                return None
            
            # Convert to RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Detect faces
            faces = self.detector(rgb_image)
            
            if len(faces) == 0:
                logger.warning(f"No faces detected in image: {image_path}")
                return None
            
            # Use the first detected face
            face = faces[0]
            
            # Get face landmarks
            if self.predictor is None:
                logger.error("Shape predictor not initialized")
                return None
            
            landmarks = self.predictor(rgb_image, face)
            
            # Get face encoding
            if self.face_rec_model is None:
                logger.error("Face recognition model not initialized")
                return None
            
            face_encoding = self.face_rec_model.compute_face_descriptor(rgb_image, landmarks)
            
            return np.array(face_encoding)
            
        except Exception as e:
            logger.error(f"Error extracting face encoding from {image_path}: {e}")
            return None
    
    def load_known_faces(self):
        """Load known faces from the database"""
        try:
            from core.models import Person, FaceImage
            
            self.known_faces = {}
            self.known_names = []
            
            # Load face encodings from CSV if it exists
            csv_path = settings.FACE_FEATURES_CSV
            if os.path.exists(csv_path):
                df = pd.read_csv(csv_path)
                for _, row in df.iterrows():
                    person_id = row['person_id']
                    encoding = np.array([float(x) for x in row['encoding'].split(',')])
                    self.known_faces[person_id] = encoding
                    self.known_names.append(person_id)
            
            logger.info(f"Loaded {len(self.known_faces)} known faces")
            
        except Exception as e:
            logger.error(f"Error loading known faces: {e}")
    
    def recognize_face(self, image):
        """Recognize faces in a given image"""
        try:
            if isinstance(image, str):
                # If image is a path, read it
                image = cv2.imread(image)
            
            if image is None:
                return []
            
            # Convert to RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Detect faces
            faces = self.detector(rgb_image)
            
            results = []
            
            for face in faces:
                # Get face landmarks
                if self.predictor is None:
                    continue
                
                landmarks = self.predictor(rgb_image, face)
                
                # Get face encoding
                if self.face_rec_model is None:
                    continue
                
                face_encoding = self.face_rec_model.compute_face_descriptor(rgb_image, landmarks)
                face_encoding = np.array(face_encoding)
                
                # Compare with known faces
                best_match = None
                best_distance = float('inf')
                
                for person_id, known_encoding in self.known_faces.items():
                    distance = np.linalg.norm(face_encoding - known_encoding)
                    if distance < best_distance and distance < self.tolerance:
                        best_distance = distance
                        best_match = person_id
                
                if best_match:
                    confidence = max(0, 1 - (best_distance / self.tolerance))
                    results.append({
                        'person_id': best_match,
                        'confidence': confidence,
                        'distance': best_distance,
                        'bbox': (face.left(), face.top(), face.right(), face.bottom())
                    })
            
            return results
            
        except Exception as e:
            logger.error(f"Error recognizing faces: {e}")
            return []
    
    def extract_features_to_csv(self):
        """Extract face features from all registered face images and save to CSV"""
        try:
            from core.models import Person, FaceImage
            
            features_data = []
            
            for person in Person.objects.all():
                face_images = FaceImage.objects.filter(person=person)
                
                for face_image in face_images:
                    image_path = face_image.image.path
                    if os.path.exists(image_path):
                        encoding = self.extract_face_encoding(image_path)
                        if encoding is not None:
                            features_data.append({
                                'person_id': person.person_id,
                                'person_name': person.name,
                                'image_path': image_path,
                                'encoding': ','.join(map(str, encoding))
                            })
            
            # Save to CSV
            if features_data:
                df = pd.DataFrame(features_data)
                df.to_csv(settings.FACE_FEATURES_CSV, index=False)
                logger.info(f"Extracted features for {len(features_data)} face images")
                
                # Reload known faces
                self.load_known_faces()
                
                return len(features_data)
            else:
                logger.warning("No face features extracted")
                return 0
                
        except Exception as e:
            logger.error(f"Error extracting features to CSV: {e}")
            return 0
    
    def capture_face_from_camera(self, person_id, num_images=5):
        """Capture face images from camera for a person"""
        try:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                logger.error("Could not open camera")
                return False
            
            captured_images = []
            count = 0
            
            while count < num_images:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Detect faces in frame
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                faces = self.detector(rgb_frame)
                
                if len(faces) > 0:
                    # Save the frame
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    filename = f"{person_id}_{timestamp}.jpg"
                    filepath = os.path.join(settings.FACE_IMAGES_DIR, filename)
                    
                    cv2.imwrite(filepath, frame)
                    captured_images.append(filepath)
                    count += 1
                    
                    logger.info(f"Captured image {count}/{num_images} for {person_id}")
            
            cap.release()
            
            if captured_images:
                logger.info(f"Successfully captured {len(captured_images)} images for {person_id}")
                return captured_images
            else:
                logger.warning(f"No images captured for {person_id}")
                return []
                
        except Exception as e:
            logger.error(f"Error capturing face from camera: {e}")
            return []
    
    def validate_face_image(self, image_path):
        """Validate if an image contains a detectable face"""
        try:
            image = cv2.imread(image_path)
            if image is None:
                return False
            
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            faces = self.detector(rgb_image)
            
            return len(faces) > 0
            
        except Exception as e:
            logger.error(f"Error validating face image {image_path}: {e}")
            return False


class CameraManager:
    """Manages camera operations for face capture and recognition"""
    
    def __init__(self):
        self.camera = None
        self.is_active = False
    
    def start_camera(self, camera_index=0):
        """Start camera capture"""
        try:
            self.camera = cv2.VideoCapture(camera_index)
            if self.camera.isOpened():
                self.is_active = True
                logger.info(f"Camera {camera_index} started successfully")
                return True
            else:
                logger.error(f"Could not open camera {camera_index}")
                return False
        except Exception as e:
            logger.error(f"Error starting camera: {e}")
            return False
    
    def stop_camera(self):
        """Stop camera capture"""
        try:
            if self.camera:
                self.camera.release()
                self.is_active = False
                logger.info("Camera stopped")
        except Exception as e:
            logger.error(f"Error stopping camera: {e}")
    
    def capture_frame(self):
        """Capture a single frame from camera"""
        try:
            if not self.is_active or not self.camera:
                return None
            
            ret, frame = self.camera.read()
            if ret:
                return frame
            else:
                logger.warning("Failed to capture frame")
                return None
                
        except Exception as e:
            logger.error(f"Error capturing frame: {e}")
            return None
    
    def get_camera_info(self):
        """Get camera information"""
        if not self.camera:
            return None
        
        try:
            width = int(self.camera.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = self.camera.get(cv2.CAP_PROP_FPS)
            
            return {
                'width': width,
                'height': height,
                'fps': fps,
                'is_active': self.is_active
            }
        except Exception as e:
            logger.error(f"Error getting camera info: {e}")
            return None


# Global instances
face_recognition_system = FaceRecognitionSystem()
camera_manager = CameraManager()


def initialize_face_recognition():
    """Initialize the face recognition system"""
    try:
        # Create necessary directories
        os.makedirs(settings.FACE_DATA_DIR, exist_ok=True)
        os.makedirs(settings.FACE_IMAGES_DIR, exist_ok=True)
        os.makedirs(settings.DLIB_DATA_DIR, exist_ok=True)
        
        # Load known faces
        face_recognition_system.load_known_faces()
        
        logger.info("Face recognition system initialized")
        return True
        
    except Exception as e:
        logger.error(f"Error initializing face recognition system: {e}")
        return False


def get_face_recognition_system():
    """Get the global face recognition system instance"""
    return face_recognition_system


def get_camera_manager():
    """Get the global camera manager instance"""
    return camera_manager