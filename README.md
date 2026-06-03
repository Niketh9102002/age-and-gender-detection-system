# Real-Time Face Detection, Age and Gender Detection System

## Overview

This project is a Computer Vision application that performs real-time face detection, age estimation, and gender classification using a webcam. The system utilizes OpenCV's Deep Neural Network (DNN) module along with pre-trained Caffe models to detect human faces and predict age and gender in real time.

The project demonstrates the practical implementation of image processing, object detection, and deep learning techniques for intelligent video analysis.

---

## Features

* Real-time webcam video processing
* Deep learning-based face detection
* Age group prediction
* Gender classification
* Bounding box visualization
* Live display of detection results
* Lightweight and efficient implementation using OpenCV

---

## Technologies Used

### Programming Language

* Python 3.x

### Libraries

* OpenCV
* NumPy

### Deep Learning Models

* OpenCV DNN Face Detector
* Age Detection Caffe Model
* Gender Detection Caffe Model

---

## Project Architecture

Webcam
↓
Video Frame Capture
↓
Face Detection
↓
Face Region Extraction
↓
Gender Detection
↓
Age Detection
↓
Display Results

---

## Folder Structure

```text
face_detection/
│
├── dataset/
│   └── Niketh.jpg
│
├── models/
│   ├── opencv_face_detector.pbtxt
│   ├── opencv_face_detector_uint8.pb
│   ├── age_deploy.prototxt
│   ├── age_net.caffemodel
│   ├── gender_deploy.prototxt
│   └── gender_net.caffemodel
│
├── face_detection.py
├── face_recognition_system.py
├── age_gender_detection.py
├── final_system.py
│
└── README.md
```

---

## Installation

### Clone the Repository

```bash
git clone <repository-url>
cd face_detection
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### Install Dependencies

```bash
pip install opencv-python numpy
```

---

## Required Model Files

Place the following files inside the `models` folder:

* opencv_face_detector.pbtxt
* opencv_face_detector_uint8.pb
* age_deploy.prototxt
* age_net.caffemodel
* gender_deploy.prototxt
* gender_net.caffemodel

---

## How It Works

1. The webcam captures live video frames.
2. The face detection model identifies human faces.
3. A bounding box is drawn around the detected face.
4. The face region is extracted from the frame.
5. The gender detection model predicts the gender.
6. The age detection model predicts the age group.
7. Results are displayed on the video feed in real time.

---

## Sample Output

```text
Name : Niketh
Gender : Male
Age : (25-32)
```

---

## Applications

* Smart Surveillance Systems
* Access Control Systems
* Human-Computer Interaction
* Retail Customer Analytics
* Attendance Monitoring Systems
* Intelligent Monitoring Solutions

---

## Future Enhancements

* Face Recognition
* Face Mask Detection
* Emotion Detection
* Attendance Management System
* Visitor Tracking
* Database Integration
* Real-Time Analytics Dashboard

---

## Learning Outcomes

Through this project, the following concepts can be understood:

* Computer Vision Fundamentals
* Image Processing
* Deep Learning-Based Object Detection
* OpenCV DNN Module
* Real-Time Video Processing
* Age and Gender Classification
* Artificial Intelligence Applications

---

## Author

Niketh Jadav

Engineering Project – Computer Vision and Artificial Intelligence
