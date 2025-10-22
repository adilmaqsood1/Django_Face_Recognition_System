from django.shortcuts import render, redirect, get_object_or_404
from django.http import JsonResponse, HttpResponse, StreamingHttpResponse
from django.views.decorators.csrf import csrf_exempt
from django.contrib import messages
from django.utils import timezone
from django.conf import settings
from datetime import datetime, date
import json
import os
import cv2
import dlib
import numpy as np
import pandas as pd
import logging
import threading
import time
from .models import Person, FaceImage, Attendance, AttendanceSession, FaceRecognitionLog


# Initialize face recognition components
detector = dlib.get_frontal_face_detector()
predictor_path = 'data_dlib/shape_predictor_68_face_landmarks.dat'
face_rec_model_path = 'data_dlib/dlib_face_recognition_resnet_model_v1.dat'

try:
    predictor = dlib.shape_predictor(str(predictor_path))
    face_reco_model = dlib.face_recognition_model_v1(str(face_rec_model_path))
except Exception as e:
    logging.warning(f"Could not load dlib models: {e}")
    predictor = None
    face_reco_model = None


def index(request):
    """Main dashboard view"""
    context = {
        'total_persons': Person.objects.filter(is_active=True).count(),
        'today_attendance': Attendance.objects.filter(date=date.today()).count(),
        'recent_attendance': Attendance.objects.filter(date=date.today()).order_by('-time')[:10],
        'active_sessions': AttendanceSession.objects.filter(is_active=True).count(),
    }
    return render(request, 'core/index.html', context)


def attendance_view(request):
    """View attendance records with date filtering"""
    selected_date = request.GET.get('selected_date', '')
    attendance_data = []
    no_data = False
    
    if selected_date:
        try:
            selected_date_obj = datetime.strptime(selected_date, '%Y-%m-%d').date()
            attendance_data = Attendance.objects.filter(date=selected_date_obj).order_by('-time')
            if not attendance_data:
                no_data = True
        except ValueError:
            messages.error(request, 'Invalid date format')
    
    context = {
        'selected_date': selected_date,
        'attendance_data': attendance_data,
        'no_data': no_data,
    }
    return render(request, 'core/attendance.html', context)


def person_registration(request):
    """Person registration view"""
    if request.method == 'POST':
        name = request.POST.get('name', '').strip()
        if name:
            # Generate person_id
            existing_persons = Person.objects.all().order_by('person_id')
            if existing_persons:
                last_person_id = existing_persons.last().person_id
                person_num = int(last_person_id.split('_')[1]) + 1
            else:
                person_num = 1
            
            person_id = f"person_{person_num}"
            
            try:
                person = Person.objects.create(
                    name=name,
                    person_id=person_id
                )
                
                # Create directory for face images
                person_dir = os.path.join(settings.FACE_IMAGES_DIR, f"{person_id}_{name}")
                os.makedirs(person_dir, exist_ok=True)
                
                messages.success(request, f'Person {name} registered successfully with ID {person_id}')
                return redirect('person_registration')
            except Exception as e:
                messages.error(request, f'Error registering person: {str(e)}')
        else:
            messages.error(request, 'Please enter a valid name')
    
    persons = Person.objects.filter(is_active=True).order_by('person_id')
    context = {'persons': persons}
    return render(request, 'core/person_registration.html', context)


def face_capture(request):
    """Face capture interface"""
    persons = Person.objects.filter(is_active=True).order_by('person_id')
    context = {'persons': persons}
    return render(request, 'core/face_capture.html', context)


def clear_data(request):
    """Clear all face data and attendance records"""
    if request.method == 'POST':
        try:
            # Clear database records
            Attendance.objects.all().delete()
            FaceImage.objects.all().delete()
            Person.objects.all().delete()
            AttendanceSession.objects.all().delete()
            FaceRecognitionLog.objects.all().delete()
            
            # Clear face images directory
            if os.path.exists(settings.FACE_IMAGES_DIR):
                import shutil
                shutil.rmtree(settings.FACE_IMAGES_DIR)
                os.makedirs(settings.FACE_IMAGES_DIR, exist_ok=True)
            
            # Clear features CSV
            if os.path.exists(settings.FACE_FEATURES_CSV):
                os.remove(settings.FACE_FEATURES_CSV)
            
            messages.success(request, 'All face data and attendance records cleared successfully')
        except Exception as e:
            messages.error(request, f'Error clearing data: {str(e)}')
    
    return redirect('index')


def extract_features(request):
    """Extract features from face images and save to CSV"""
    if request.method == 'POST':
        try:
            if not predictor or not face_reco_model:
                messages.error(request, 'Face recognition models not loaded')
                return redirect('index')
            
            persons = Person.objects.filter(is_active=True)
            features_data = []
            
            for person in persons:
                person_dir = os.path.join(settings.FACE_IMAGES_DIR, f"{person.person_id}_{person.name}")
                if os.path.exists(person_dir):
                    features_list = []
                    image_files = [f for f in os.listdir(person_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                    
                    for image_file in image_files:
                        image_path = os.path.join(person_dir, image_file)
                        features = extract_128d_features(image_path)
                        if features is not None:
                            features_list.append(features)
                    
                    if features_list:
                        # Calculate mean features
                        mean_features = np.array(features_list).mean(axis=0)
                        person.set_face_features(mean_features.tolist())
                        person.save()
                        
                        # Prepare for CSV
                        csv_row = [person.name] + mean_features.tolist()
                        features_data.append(csv_row)
            
            # Save to CSV
            if features_data:
                df = pd.DataFrame(features_data)
                os.makedirs(os.path.dirname(settings.FACE_FEATURES_CSV), exist_ok=True)
                df.to_csv(settings.FACE_FEATURES_CSV, header=False, index=False)
                messages.success(request, f'Features extracted for {len(features_data)} persons')
            else:
                messages.warning(request, 'No face images found to extract features')
                
        except Exception as e:
            messages.error(request, f'Error extracting features: {str(e)}')
    
    return redirect('index')


def extract_128d_features(image_path):
    """Extract 128D features from a single image"""
    try:
        img = cv2.imread(image_path)
        if img is None:
            return None
        
        faces = detector(img, 1)
        if len(faces) > 0:
            shape = predictor(img, faces[0])
            face_descriptor = face_reco_model.compute_face_descriptor(img, shape)
            return np.array(face_descriptor)
        return None
    except Exception as e:
        logging.error(f"Error extracting features from {image_path}: {e}")
        return None


def start_recognition(request):
    """Start face recognition session"""
    if request.method == 'POST':
        session_name = request.POST.get('session_name', f'Session_{timezone.now().strftime("%Y%m%d_%H%M%S")}')
        
        # End any active sessions
        AttendanceSession.objects.filter(is_active=True).update(is_active=False, end_time=timezone.now())
        
        # Create new session
        session = AttendanceSession.objects.create(
            session_name=session_name,
            is_active=True
        )
        
        messages.success(request, f'Recognition session "{session_name}" started')
        return JsonResponse({'status': 'success', 'session_id': session.id})
    
    return render(request, 'core/recognition.html')


def stop_recognition(request):
    """Stop active face recognition session"""
    if request.method == 'POST':
        active_sessions = AttendanceSession.objects.filter(is_active=True)
        for session in active_sessions:
            session.is_active = False
            session.end_time = timezone.now()
            session.save()
        
        messages.success(request, 'Recognition session stopped')
        return JsonResponse({'status': 'success'})
    
    return redirect('start_recognition')


@csrf_exempt
def save_face_image(request):
    """Save captured face image via AJAX"""
    if request.method == 'POST':
        try:
            person_id = request.POST.get('person_id')
            image_data = request.FILES.get('image')
            
            if not person_id or not image_data:
                return JsonResponse({'status': 'error', 'message': 'Missing person ID or image data'})
            
            person = get_object_or_404(Person, person_id=person_id)
            
            # Create person directory
            person_dir = os.path.join(settings.FACE_IMAGES_DIR, f"{person.person_id}_{person.name}")
            os.makedirs(person_dir, exist_ok=True)
            
            # Generate image filename
            existing_images = FaceImage.objects.filter(person=person).count()
            image_name = f"img_face_{existing_images + 1}.jpg"
            image_path = os.path.join(person_dir, image_name)
            
            # Save image file
            with open(image_path, 'wb') as f:
                for chunk in image_data.chunks():
                    f.write(chunk)
            
            # Save to database
            FaceImage.objects.create(
                person=person,
                image_path=image_path,
                image_name=image_name
            )
            
            return JsonResponse({
                'status': 'success', 
                'message': f'Face image saved for {person.name}',
                'image_count': existing_images + 1
            })
            
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)})
    
    return JsonResponse({'status': 'error', 'message': 'Invalid request method'})


def recognition_status(request):
    """Get current recognition session status"""
    active_session = AttendanceSession.objects.filter(is_active=True).first()
    
    if active_session:
        recent_logs = FaceRecognitionLog.objects.filter(
            session=active_session
        ).order_by('-timestamp')[:10]
        
        today_attendance = Attendance.objects.filter(date=date.today()).count()
        
        return JsonResponse({
            'status': 'active',
            'session_name': active_session.session_name,
            'start_time': active_session.start_time.isoformat(),
            'total_recognitions': active_session.total_recognitions,
            'today_attendance': today_attendance,
            'recent_logs': [
                {
                    'person': log.recognized_person.name if log.recognized_person else 'Unknown',
                    'confidence': log.confidence_score,
                    'timestamp': log.timestamp.strftime('%H:%M:%S'),
                    'successful': log.is_successful
                }
                for log in recent_logs
            ]
        })
    
    return JsonResponse({'status': 'inactive'})


def attendance_report(request):
    """Generate attendance reports"""
    start_date = request.GET.get('start_date')
    end_date = request.GET.get('end_date')
    
    attendance_data = Attendance.objects.all()
    
    if start_date:
        try:
            start_date_obj = datetime.strptime(start_date, '%Y-%m-%d').date()
            attendance_data = attendance_data.filter(date__gte=start_date_obj)
        except ValueError:
            messages.error(request, 'Invalid start date format')
    
    if end_date:
        try:
            end_date_obj = datetime.strptime(end_date, '%Y-%m-%d').date()
            attendance_data = attendance_data.filter(date__lte=end_date_obj)
        except ValueError:
            messages.error(request, 'Invalid end date format')
    
    attendance_data = attendance_data.order_by('-date', '-time')
    
    # Generate summary statistics
    total_records = attendance_data.count()
    unique_persons = attendance_data.values('name').distinct().count()
    date_range = attendance_data.aggregate(
        min_date=models.Min('date'),
        max_date=models.Max('date')
    )
    
    context = {
        'attendance_data': attendance_data,
        'start_date': start_date,
        'end_date': end_date,
        'total_records': total_records,
        'unique_persons': unique_persons,
        'date_range': date_range,
    }
    
    return render(request, 'core/attendance_report.html', context)