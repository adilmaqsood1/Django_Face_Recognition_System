"""
Attendance tracking utilities for the Django face recognition system.
Handles attendance sessions, logging, and real-time recognition.
"""

import cv2
import threading
import time
from datetime import datetime, timedelta
from django.utils import timezone
from django.db import transaction
from core.models import Person, Attendance, AttendanceSession, FaceRecognitionLog
from core.utils.face_recognition import get_face_recognition_system, get_camera_manager
import logging

logger = logging.getLogger(__name__)


class AttendanceTracker:
    """Manages attendance tracking sessions and real-time recognition"""
    
    def __init__(self):
        self.current_session = None
        self.is_running = False
        self.recognition_thread = None
        self.face_system = get_face_recognition_system()
        self.camera_manager = get_camera_manager()
        self.detection_interval = 2.0  # seconds between detections
        self.confidence_threshold = 0.6
        self.last_detections = {}  # Track last detection time for each person
        self.cooldown_period = 30  # seconds before same person can be detected again
    
    def start_session(self, session_name=None, confidence_threshold=0.6, detection_interval=2.0):
        """Start a new attendance tracking session"""
        try:
            if self.is_running:
                logger.warning("Attendance session already running")
                return False
            
            # Create new session
            session_name = session_name or f"Session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            with transaction.atomic():
                self.current_session = AttendanceSession.objects.create(
                    name=session_name,
                    start_time=timezone.now(),
                    is_active=True
                )
            
            self.confidence_threshold = confidence_threshold
            self.detection_interval = detection_interval
            self.last_detections = {}
            
            # Start camera
            if not self.camera_manager.start_camera():
                logger.error("Failed to start camera")
                self.current_session.is_active = False
                self.current_session.save()
                return False
            
            # Load known faces
            self.face_system.load_known_faces()
            
            # Start recognition thread
            self.is_running = True
            self.recognition_thread = threading.Thread(target=self._recognition_loop)
            self.recognition_thread.daemon = True
            self.recognition_thread.start()
            
            logger.info(f"Attendance session '{session_name}' started successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error starting attendance session: {e}")
            return False
    
    def stop_session(self):
        """Stop the current attendance tracking session"""
        try:
            if not self.is_running:
                logger.warning("No attendance session running")
                return False
            
            # Stop recognition loop
            self.is_running = False
            
            # Wait for thread to finish
            if self.recognition_thread and self.recognition_thread.is_alive():
                self.recognition_thread.join(timeout=5)
            
            # Stop camera
            self.camera_manager.stop_camera()
            
            # Update session
            if self.current_session:
                with transaction.atomic():
                    self.current_session.end_time = timezone.now()
                    self.current_session.is_active = False
                    self.current_session.save()
                
                logger.info(f"Attendance session '{self.current_session.name}' stopped")
            
            self.current_session = None
            return True
            
        except Exception as e:
            logger.error(f"Error stopping attendance session: {e}")
            return False
    
    def _recognition_loop(self):
        """Main recognition loop running in separate thread"""
        logger.info("Recognition loop started")
        
        while self.is_running:
            try:
                # Capture frame from camera
                frame = self.camera_manager.capture_frame()
                if frame is None:
                    time.sleep(0.1)
                    continue
                
                # Perform face recognition
                results = self.face_system.recognize_face(frame)
                
                # Process recognition results
                for result in results:
                    self._process_recognition_result(result, frame)
                
                # Wait for next detection
                time.sleep(self.detection_interval)
                
            except Exception as e:
                logger.error(f"Error in recognition loop: {e}")
                time.sleep(1)
        
        logger.info("Recognition loop stopped")
    
    def _process_recognition_result(self, result, frame):
        """Process a single recognition result"""
        try:
            person_id = result['person_id']
            confidence = result['confidence']
            
            # Check confidence threshold
            if confidence < self.confidence_threshold:
                return
            
            # Check cooldown period
            current_time = timezone.now()
            if person_id in self.last_detections:
                time_diff = (current_time - self.last_detections[person_id]).total_seconds()
                if time_diff < self.cooldown_period:
                    return
            
            # Get person from database
            try:
                person = Person.objects.get(person_id=person_id)
            except Person.DoesNotExist:
                logger.warning(f"Person with ID {person_id} not found in database")
                return
            
            # Record attendance
            with transaction.atomic():
                attendance = Attendance.objects.create(
                    person=person,
                    timestamp=current_time,
                    confidence=confidence,
                    session=self.current_session
                )
                
                # Log recognition event
                FaceRecognitionLog.objects.create(
                    person=person,
                    confidence=confidence,
                    timestamp=current_time,
                    session=self.current_session,
                    status='detected'
                )
            
            # Update last detection time
            self.last_detections[person_id] = current_time
            
            logger.info(f"Attendance recorded for {person.name} (ID: {person_id}) with confidence {confidence:.2f}")
            
        except Exception as e:
            logger.error(f"Error processing recognition result: {e}")
    
    def get_session_status(self):
        """Get current session status and statistics"""
        try:
            if not self.current_session:
                return {
                    'is_active': False,
                    'session': None,
                    'camera_active': self.camera_manager.is_active,
                    'stats': {}
                }
            
            # Calculate session statistics
            session_start = self.current_session.start_time
            current_time = timezone.now()
            duration = (current_time - session_start).total_seconds()
            
            # Get attendance count for this session
            total_detections = Attendance.objects.filter(session=self.current_session).count()
            unique_people = Attendance.objects.filter(session=self.current_session).values('person').distinct().count()
            
            # Get average confidence
            avg_confidence = 0
            if total_detections > 0:
                attendances = Attendance.objects.filter(session=self.current_session)
                avg_confidence = sum(a.confidence for a in attendances) / total_detections
            
            # Get recent detections (last 10)
            recent_detections = Attendance.objects.filter(
                session=self.current_session
            ).select_related('person').order_by('-timestamp')[:10]
            
            return {
                'is_active': self.is_running,
                'session': {
                    'id': self.current_session.id,
                    'name': self.current_session.name,
                    'start_time': session_start,
                    'duration': duration
                },
                'camera_active': self.camera_manager.is_active,
                'settings': {
                    'confidence_threshold': self.confidence_threshold,
                    'detection_interval': self.detection_interval,
                    'cooldown_period': self.cooldown_period
                },
                'stats': {
                    'total_detections': total_detections,
                    'unique_people': unique_people,
                    'average_confidence': avg_confidence,
                    'detection_rate': total_detections / (duration / 60) if duration > 0 else 0  # per minute
                },
                'recent_detections': [
                    {
                        'person_name': det.person.name,
                        'person_id': det.person.person_id,
                        'timestamp': det.timestamp,
                        'confidence': det.confidence
                    }
                    for det in recent_detections
                ]
            }
            
        except Exception as e:
            logger.error(f"Error getting session status: {e}")
            return {
                'is_active': False,
                'session': None,
                'camera_active': False,
                'stats': {},
                'error': str(e)
            }
    
    def update_settings(self, confidence_threshold=None, detection_interval=None, cooldown_period=None):
        """Update recognition settings during active session"""
        try:
            if confidence_threshold is not None:
                self.confidence_threshold = max(0.1, min(1.0, confidence_threshold))
            
            if detection_interval is not None:
                self.detection_interval = max(0.5, min(10.0, detection_interval))
            
            if cooldown_period is not None:
                self.cooldown_period = max(5, min(300, cooldown_period))
            
            logger.info(f"Settings updated: confidence={self.confidence_threshold}, interval={self.detection_interval}, cooldown={self.cooldown_period}")
            return True
            
        except Exception as e:
            logger.error(f"Error updating settings: {e}")
            return False
    
    def get_camera_frame(self):
        """Get current camera frame for live preview"""
        try:
            if not self.camera_manager.is_active:
                return None
            
            frame = self.camera_manager.capture_frame()
            if frame is None:
                return None
            
            # Optionally draw face detection boxes
            if self.is_running:
                results = self.face_system.recognize_face(frame)
                for result in results:
                    bbox = result['bbox']
                    confidence = result['confidence']
                    person_id = result['person_id']
                    
                    # Draw bounding box
                    color = (0, 255, 0) if confidence >= self.confidence_threshold else (0, 255, 255)
                    cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
                    
                    # Draw label
                    label = f"{person_id}: {confidence:.2f}"
                    cv2.putText(frame, label, (bbox[0], bbox[1] - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            return frame
            
        except Exception as e:
            logger.error(f"Error getting camera frame: {e}")
            return None


class AttendanceReportGenerator:
    """Generates attendance reports and statistics"""
    
    @staticmethod
    def generate_daily_report(date=None):
        """Generate daily attendance report"""
        try:
            if date is None:
                date = timezone.now().date()
            
            # Get attendance for the day
            start_time = timezone.make_aware(datetime.combine(date, datetime.min.time()))
            end_time = start_time + timedelta(days=1)
            
            attendances = Attendance.objects.filter(
                timestamp__gte=start_time,
                timestamp__lt=end_time
            ).select_related('person', 'session').order_by('timestamp')
            
            # Calculate statistics
            total_attendance = attendances.count()
            unique_people = attendances.values('person').distinct().count()
            avg_confidence = 0
            
            if total_attendance > 0:
                avg_confidence = sum(a.confidence for a in attendances) / total_attendance
            
            # Group by person
            person_stats = {}
            for attendance in attendances:
                person_id = attendance.person.person_id
                if person_id not in person_stats:
                    person_stats[person_id] = {
                        'person': attendance.person,
                        'first_seen': attendance.timestamp,
                        'last_seen': attendance.timestamp,
                        'total_detections': 0,
                        'avg_confidence': 0,
                        'confidences': []
                    }
                
                stats = person_stats[person_id]
                stats['last_seen'] = attendance.timestamp
                stats['total_detections'] += 1
                stats['confidences'].append(attendance.confidence)
            
            # Calculate average confidence for each person
            for person_id, stats in person_stats.items():
                if stats['confidences']:
                    stats['avg_confidence'] = sum(stats['confidences']) / len(stats['confidences'])
            
            return {
                'date': date,
                'total_attendance': total_attendance,
                'unique_people': unique_people,
                'avg_confidence': avg_confidence,
                'person_stats': person_stats,
                'attendances': attendances
            }
            
        except Exception as e:
            logger.error(f"Error generating daily report: {e}")
            return None
    
    @staticmethod
    def generate_period_report(start_date, end_date):
        """Generate attendance report for a date range"""
        try:
            start_time = timezone.make_aware(datetime.combine(start_date, datetime.min.time()))
            end_time = timezone.make_aware(datetime.combine(end_date, datetime.max.time()))
            
            attendances = Attendance.objects.filter(
                timestamp__gte=start_time,
                timestamp__lte=end_time
            ).select_related('person', 'session').order_by('timestamp')
            
            # Daily breakdown
            daily_stats = {}
            current_date = start_date
            while current_date <= end_date:
                daily_report = AttendanceReportGenerator.generate_daily_report(current_date)
                if daily_report:
                    daily_stats[current_date] = daily_report
                current_date += timedelta(days=1)
            
            # Overall statistics
            total_attendance = attendances.count()
            unique_people = attendances.values('person').distinct().count()
            total_days = (end_date - start_date).days + 1
            avg_daily_attendance = total_attendance / total_days if total_days > 0 else 0
            
            return {
                'start_date': start_date,
                'end_date': end_date,
                'total_attendance': total_attendance,
                'unique_people': unique_people,
                'total_days': total_days,
                'avg_daily_attendance': avg_daily_attendance,
                'daily_stats': daily_stats,
                'attendances': attendances
            }
            
        except Exception as e:
            logger.error(f"Error generating period report: {e}")
            return None


# Global attendance tracker instance
attendance_tracker = AttendanceTracker()


def get_attendance_tracker():
    """Get the global attendance tracker instance"""
    return attendance_tracker