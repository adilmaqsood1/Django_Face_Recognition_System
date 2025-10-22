from django.db import models
from django.utils import timezone
import json


class Person(models.Model):
    """Model to store registered persons for face recognition"""
    name = models.CharField(max_length=100, unique=True)
    person_id = models.CharField(max_length=50, unique=True)  # person_1, person_2, etc.
    registration_date = models.DateTimeField(default=timezone.now)
    is_active = models.BooleanField(default=True)
    face_features = models.TextField(blank=True, null=True)  # JSON string of 128D features
    
    class Meta:
        ordering = ['person_id']
        
    def __str__(self):
        return f"{self.person_id} - {self.name}"
    
    def set_face_features(self, features_list):
        """Store face features as JSON string"""
        self.face_features = json.dumps(features_list)
    
    def get_face_features(self):
        """Retrieve face features as list"""
        if self.face_features:
            return json.loads(self.face_features)
        return []


class FaceImage(models.Model):
    """Model to store face images for each person"""
    person = models.ForeignKey(Person, on_delete=models.CASCADE, related_name='face_images')
    image_path = models.CharField(max_length=500)
    image_name = models.CharField(max_length=100)
    upload_date = models.DateTimeField(default=timezone.now)
    is_processed = models.BooleanField(default=False)
    
    class Meta:
        ordering = ['upload_date']
        
    def __str__(self):
        return f"{self.person.name} - {self.image_name}"


class Attendance(models.Model):
    """Model to store attendance records"""
    name = models.CharField(max_length=100)
    time = models.TimeField()
    date = models.DateField()
    person = models.ForeignKey(Person, on_delete=models.SET_NULL, null=True, blank=True)
    confidence_score = models.FloatField(null=True, blank=True)  # Face recognition confidence
    
    class Meta:
        unique_together = ['name', 'date']  # One attendance per person per day
        ordering = ['-date', '-time']
        
    def __str__(self):
        return f"{self.name} - {self.date} at {self.time}"


class AttendanceSession(models.Model):
    """Model to track face recognition sessions"""
    session_name = models.CharField(max_length=100)
    start_time = models.DateTimeField(default=timezone.now)
    end_time = models.DateTimeField(null=True, blank=True)
    is_active = models.BooleanField(default=True)
    total_recognitions = models.IntegerField(default=0)
    
    class Meta:
        ordering = ['-start_time']
        
    def __str__(self):
        return f"Session: {self.session_name} - {self.start_time.date()}"


class FaceRecognitionLog(models.Model):
    """Model to log face recognition attempts"""
    session = models.ForeignKey(AttendanceSession, on_delete=models.CASCADE, related_name='recognition_logs')
    timestamp = models.DateTimeField(default=timezone.now)
    recognized_person = models.ForeignKey(Person, on_delete=models.SET_NULL, null=True, blank=True)
    confidence_score = models.FloatField()
    is_successful = models.BooleanField(default=False)
    frame_number = models.IntegerField(null=True, blank=True)
    
    class Meta:
        ordering = ['-timestamp']
        
    def __str__(self):
        person_name = self.recognized_person.name if self.recognized_person else "Unknown"
        return f"{person_name} - {self.confidence_score:.2f} - {self.timestamp}"