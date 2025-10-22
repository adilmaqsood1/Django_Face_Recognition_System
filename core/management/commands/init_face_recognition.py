"""
Django management command to initialize the face recognition system.
Downloads required dlib models and sets up directories.
"""

import os
import urllib.request
from django.core.management.base import BaseCommand
from django.conf import settings


class Command(BaseCommand):
    help = 'Initialize face recognition system by downloading required models and setting up directories'
    
    def add_arguments(self, parser):
        parser.add_argument(
            '--skip-download',
            action='store_true',
            help='Skip downloading dlib models (use if already downloaded)',
        )
    
    def handle(self, *args, **options):
        self.stdout.write(self.style.SUCCESS('Initializing Face Recognition System...'))
        
        # Create necessary directories
        self.create_directories()
        
        # Download dlib models if not skipping
        if not options['skip_download']:
            self.download_dlib_models()
        
        self.stdout.write(self.style.SUCCESS('Face Recognition System initialized successfully!'))
    
    def create_directories(self):
        """Create necessary directories for the face recognition system"""
        directories = [
            settings.FACE_DATA_DIR,
            settings.FACE_IMAGES_DIR,
            settings.DLIB_DATA_DIR,
            settings.MEDIA_ROOT,
            settings.STATIC_ROOT,
        ]
        
        for directory in directories:
            if directory and not os.path.exists(directory):
                os.makedirs(directory, exist_ok=True)
                self.stdout.write(f'Created directory: {directory}')
            else:
                self.stdout.write(f'Directory already exists: {directory}')
    
    def download_dlib_models(self):
        """Download required dlib models"""
        models = [
            {
                'name': 'shape_predictor_68_face_landmarks.dat',
                'url': 'http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2',
                'compressed': True
            },
            {
                'name': 'dlib_face_recognition_resnet_model_v1.dat',
                'url': 'http://dlib.net/files/dlib_face_recognition_resnet_model_v1.dat.bz2',
                'compressed': True
            }
        ]
        
        for model in models:
            model_path = os.path.join(settings.DLIB_DATA_DIR, model['name'])
            
            if os.path.exists(model_path):
                self.stdout.write(f'Model already exists: {model["name"]}')
                continue
            
            self.stdout.write(f'Downloading {model["name"]}...')
            
            try:
                if model['compressed']:
                    # Download compressed file
                    compressed_path = model_path + '.bz2'
                    urllib.request.urlretrieve(model['url'], compressed_path)
                    
                    # Decompress
                    import bz2
                    with bz2.BZ2File(compressed_path, 'rb') as f_in:
                        with open(model_path, 'wb') as f_out:
                            f_out.write(f_in.read())
                    
                    # Remove compressed file
                    os.remove(compressed_path)
                else:
                    urllib.request.urlretrieve(model['url'], model_path)
                
                self.stdout.write(self.style.SUCCESS(f'Downloaded: {model["name"]}'))
                
            except Exception as e:
                self.stdout.write(
                    self.style.ERROR(f'Failed to download {model["name"]}: {e}')
                )
                self.stdout.write(
                    self.style.WARNING(
                        f'You can manually download {model["name"]} from {model["url"]} '
                        f'and place it in {settings.DLIB_DATA_DIR}'
                    )
                )