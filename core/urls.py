from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('attendance/', views.attendance_view, name='attendance'),
    path('register/', views.person_registration, name='person_registration'),
    path('capture/', views.face_capture, name='face_capture'),
    path('recognition/', views.start_recognition, name='start_recognition'),
    path('recognition/stop/', views.stop_recognition, name='stop_recognition'),
    path('recognition/status/', views.recognition_status, name='recognition_status'),
    path('clear-data/', views.clear_data, name='clear_data'),
    path('extract-features/', views.extract_features, name='extract_features'),
    path('save-face-image/', views.save_face_image, name='save_face_image'),
    path('reports/', views.attendance_report, name='attendance_report'),
]