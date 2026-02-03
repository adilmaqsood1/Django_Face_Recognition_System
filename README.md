# Django Face Recognition Attendance System

A modern, web-based face recognition attendance system built with Django, featuring a futuristic black and white UI design. This system integrates computer vision and machine learning to provide automated attendance tracking through facial recognition.

## Features

- **Real-time Face Recognition**: Live camera feed with face detection and recognition
- **Attendance Tracking**: Automated attendance logging with confidence scores
- **Person Management**: Register new people with face images
- **Session Management**: Start/stop attendance sessions with customizable settings
- **Comprehensive Reports**: Daily, weekly, and custom date range reports with statistics
- **Modern UI**: Futuristic black and white design with responsive layout
- **Data Export**: Export attendance data to CSV and PDF formats
- **Live Dashboard**: Real-time updates and system status monitoring

## Technology Stack

- **Backend**: Django 4.2+
- **Computer Vision**: OpenCV, dlib
- **Machine Learning**: NumPy, scikit-learn, pandas
- **Frontend**: HTML5, CSS3, JavaScript (Vanilla)
- **Database**: SQLite (default), PostgreSQL (production ready)
- **UI Framework**: Custom CSS with modern design principles

## Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package installer)
- Git
- Webcam or camera device

### Step 1: Install Dependencies

```bash
pip install -r https://github.com/adilmaqsood1/Django_Face_Recognition_System/raw/refs/heads/main/Django_Face_App/__pycache__/Django_Face_System_Recognition_3.7.zip
```

**Note**: Installing dlib might require additional system dependencies:
- **Windows**: Install Visual Studio Build Tools or use pre-compiled wheels
- **macOS**: Install cmake: `brew install cmake`
- **Linux**: Install cmake and build essentials: `sudo apt-get install cmake build-essential`

### Step 2: Initialize the Database

```bash
python https://github.com/adilmaqsood1/Django_Face_Recognition_System/raw/refs/heads/main/Django_Face_App/__pycache__/Django_Face_System_Recognition_3.7.zip makemigrations
python https://github.com/adilmaqsood1/Django_Face_Recognition_System/raw/refs/heads/main/Django_Face_App/__pycache__/Django_Face_System_Recognition_3.7.zip migrate
```

### Step 3: Initialize Face Recognition System

```bash
python https://github.com/adilmaqsood1/Django_Face_Recognition_System/raw/refs/heads/main/Django_Face_App/__pycache__/Django_Face_System_Recognition_3.7.zip init_face_recognition
```

This command will:
- Create necessary directories
- Download required dlib models (shape predictor and face recognition model)
- Set up the face recognition system

### Step 4: Run the Development Server

```bash
python https://github.com/adilmaqsood1/Django_Face_Recognition_System/raw/refs/heads/main/Django_Face_App/__pycache__/Django_Face_System_Recognition_3.7.zip runserver
```

Visit `http://127.0.0.1:8000` to access the application.

## Usage

### 1. Person Registration
1. Navigate to **Person Registration** from the dashboard
2. Fill in the person's details (Name, ID, Email, Department)
3. Submit the form to register the person

### 2. Face Capture
1. Go to **Face Capture** section
2. Select the registered person from the dropdown
3. Start the camera and capture multiple face images
4. Save the captured images for training

### 3. Extract Features
1. After capturing face images, go to **Extract Features**
2. Click the extract button to process all face images
3. This creates the face recognition database

### 4. Start Attendance Session
1. Navigate to **Recognition** section
2. Configure session settings (confidence threshold, detection interval)
3. Click **Start Recognition** to begin the session
4. The system will automatically detect and log attendance

### 5. View Reports
1. Go to **Reports** section
2. Select date range and report type
3. View comprehensive statistics and charts
4. Export data in CSV or PDF format

## File Structure

```
Django_Face_App/
├── core/                      # Main Django app
│   ├── https://github.com/adilmaqsood1/Django_Face_Recognition_System/raw/refs/heads/main/Django_Face_App/__pycache__/Django_Face_System_Recognition_3.7.zip              # Database models
│   ├── https://github.com/adilmaqsood1/Django_Face_Recognition_System/raw/refs/heads/main/Django_Face_App/__pycache__/Django_Face_System_Recognition_3.7.zip               # View functions
│   ├── https://github.com/adilmaqsood1/Django_Face_Recognition_System/raw/refs/heads/main/Django_Face_App/__pycache__/Django_Face_System_Recognition_3.7.zip                # URL routing
│   ├── utils/                 # Utility modules
│   ├── templates/core/        # HTML templates
│   └── static/core/           # CSS, JS, images
├── django_face_app/           # Django project settings
├── face_data/                 # Face recognition data
├── media/                     # User uploaded files
├── static/                    # Static files
└── https://github.com/adilmaqsood1/Django_Face_Recognition_System/raw/refs/heads/main/Django_Face_App/__pycache__/Django_Face_System_Recognition_3.7.zip           # Python dependencies
```

## Contributing

Contributions are welcome! Please feel free to submit a pull request or open an issue if you find any bugs or have any suggestions.

## License

This project is licensed under the MIT License.


