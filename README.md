# Intelligent Fire, Smoke, and Human Detection System

### with Location-Aware Alerts using YOLOv8 and YOLOv9 on Edge Devices

A real-time deep learning based system that detects fire, smoke, and human presence from live camera feeds and dispatches location-aware WhatsApp alerts during emergencies. The system is deployed locally on commodity edge hardware without any dependence on cloud-based inference.

---

## Table of Contents

1. [Overview](#overview)
2. [Features](#features)
3. [Technology Stack](#technology-stack)
4. [System Architecture](#system-architecture)
5. [Project Structure](#project-structure)
6. [Prerequisites](#prerequisites)
7. [Installation](#installation)
8. [Configuration](#configuration)
9. [Running the Project](#running-the-project)
10. [Usage](#usage)
11. [Model Performance](#model-performance)
12. [Troubleshooting](#troubleshooting)
13. [Authors](#authors)

---

## Overview

Conventional fire detection systems rely primarily on point sensors such as smoke and heat detectors, which can be slow to respond and provide no visual context about the scene or the people present in it. This project addresses these limitations through a deep learning based approach that performs real-time multi-class detection of fire, smoke, and humans directly from camera feeds.

The system is implemented as a Python desktop application built with Tkinter and OpenCV, integrated with YOLOv8 and YOLOv9 models trained on a custom dataset of approximately 10,000 annotated images. When a hazard is detected with high confidence, the application captures the annotated frame, identifies the source camera with its mapped physical location, and dispatches a WhatsApp notification through the Twilio API.

The application has been developed and tested on a laptop with an Intel i5 processor and 8 GB of RAM without a dedicated GPU, demonstrating that practical fire safety monitoring can be achieved on commonly available hardware.

---

## Features

- Multi-class detection of fire, smoke, and human presence in a single inference pass
- Real-time inference at 15 to 18 frames per second on CPU-only hardware
- Support for both laptop webcam and IP camera streams (via the Android IP Webcam application)
- Static image upload mode for offline analysis
- Camera-to-location mapping so each detection is reported with a meaningful location label
- Automated WhatsApp alerts containing annotated snapshots, camera identification, location, and timestamp
- User authentication system backed by a MySQL database hosted on XAMPP
- Tkinter-based desktop graphical user interface with login, registration, and detection control views
- Comparative implementation of both YOLOv8-n and YOLOv9-s architectures

---

## Technology Stack

| Category             | Tools and Libraries                                            |
|----------------------|----------------------------------------------------------------|
| Programming Language | Python 3.10.8                                                  |
| Deep Learning        | Ultralytics YOLOv8, YOLOv9, PyTorch                            |
| Computer Vision      | OpenCV, Pillow                                                 |
| GUI Framework        | Tkinter                                                        |
| Database             | MySQL (managed via XAMPP)                                      |
| Messaging API        | Twilio WhatsApp Business API                                   |
| Public Tunneling     | Ngrok (for exposing local snapshot server to Twilio)           |
| Mobile Streaming     | IP Webcam (Android application)                                |
| Dataset Source       | Roboflow                                                       |

---

## System Architecture

The application follows a modular pipeline. The user interacts with the Tkinter GUI, which authenticates the user against a MySQL database. After login, the user selects an input source (image upload, laptop webcam, or IP camera). Frames flow into the YOLO inference module, which produces class predictions and bounding boxes. The results are rendered onto the frame, and a location mapping module attaches camera and location metadata. When a high-confidence fire detection occurs, the alert system dispatches a WhatsApp message containing the annotated snapshot and contextual information.

```
   User
    |
    v
+------------------+        +-------------------+
|   Tkinter GUI    | -----> |  Authentication   | <----> MySQL DB
+------------------+        +-------------------+
    |
    v
+------------------+
|   Input Module   | <----  Laptop Webcam / IP Camera / Image Upload
+------------------+
    |
    v
+------------------+
| YOLO Inference   | <----  best.pt (trained weights)
+------------------+
    |
    v
+------------------+
|  Bounding Box    |
|    Renderer      |
+------------------+
    |
    v
+----------------------+        +---------------------+
|  Location Mapping    | -----> |    Alert System     |
| (Camera ID -> Place) |        |  (WhatsApp/Twilio)  |
+----------------------+        +---------------------+
    |
    v
+------------------+
|  Result Display  |
+------------------+
```

---

## Project Structure

```
PROJECT CODE/
|
+-- Backend/
|   +-- best.pt                           # Trained YOLOv8 model weights
|   +-- human-in-fire-yolov8.ipynb        # YOLOv8 training notebook
|   +-- human-in-fire-yolov9.ipynb        # YOLOv9 training notebook
|   +-- train/                            # Training images and labels (80%)
|   +-- valid/                            # Validation images and labels (10%)
|   +-- test/                             # Test images and labels (10%)
|
+-- Frontend/
|   +-- app_ip.py                         # Main application entry point
|   +-- best.pt                           # YOLO weights used at runtime
|   +-- db.sql                            # MySQL schema for the user database
|   +-- requirements.txt                  # Python dependency list
|   +-- arto-suraj-PUolNw2Een0-unsplash.jpg   # GUI background image
|   +-- alerts/                           # Created at runtime; stores snapshots
|   +-- media/                            # Additional media assets
|
+-- README.md
```

---

## Prerequisites

### Hardware

| Component | Minimum                              | Recommended                        |
|-----------|--------------------------------------|------------------------------------|
| Processor | Intel Core i5 (8th generation)       | Intel Core i7 or higher            |
| RAM       | 8 GB                                 | 16 GB                              |
| Storage   | 5 GB free disk space                 | 10 GB free disk space              |
| Camera    | Built-in webcam or Android phone     | Android phone with IP Webcam app   |
| OS        | Windows 10 or Windows 11             | Windows 11                         |

The project has been developed and tested exclusively on Windows. Path conventions, MySQL configuration, and Tkinter rendering have not been verified on macOS or Linux.

### Software

- Python 3.10.8
- XAMPP (with MySQL service enabled)
- Ngrok account and CLI tool
- Twilio account with the WhatsApp Sandbox enabled
- IP Webcam (free Android application from the Google Play Store)
- A modern web browser to access phpMyAdmin

---

## Installation

### Step 1. Obtain the Project Files

Clone the repository or download the project archive and extract it to a working directory.

```
cd "PROJECT CODE/Frontend"
```

### Step 2. Set Up a Python Virtual Environment

It is recommended to isolate the project dependencies inside a virtual environment.

```
python -m venv venv
venv\Scripts\activate
```

### Step 3. Install Python Dependencies

All required Python packages are listed in `requirements.txt`.

```
pip install -r requirements.txt
```

### Step 4. Configure the MySQL Database

1. Open the XAMPP Control Panel and start the Apache and MySQL services.
2. Open a web browser and navigate to `http://localhost/phpmyadmin/`.
3. In phpMyAdmin, click the **Import** tab.
4. Select the `db.sql` file located inside the `Frontend/` folder and click **Go**.

This will automatically create the `fire_detection_system` database along with the `users` table that stores account credentials.

If your XAMPP MySQL service is running on a port other than the default `3306`, update the `port` parameter in the `connect_db()` function inside `app_ip.py` accordingly. The current configuration uses port `3307`.

### Step 5. Set Up Ngrok

Ngrok is required to expose the local snapshot server to the public internet so that Twilio can fetch the annotated images and attach them to outgoing WhatsApp messages.

1. Sign up for an account at https://ngrok.com.
2. Download and install the Ngrok CLI for Windows.
3. Authenticate the CLI using the auth token provided in the Ngrok dashboard.

```
ngrok config add-authtoken YOUR_NGROK_AUTH_TOKEN
```

### Step 6. Set Up Twilio WhatsApp

1. Sign up for an account at https://www.twilio.com.
2. Navigate to **Messaging > Try it out > Send a WhatsApp message**.
3. From your phone, send the join code displayed in the Twilio Sandbox (for example, `join orange-tiger`) to the Twilio WhatsApp number.
4. Note down the following values from the Twilio dashboard:
   - Account SID
   - Auth Token
   - Twilio WhatsApp number (typically `whatsapp:+14155238886`)
   - Your verified WhatsApp recipient number

### Step 7. Configure the IP Webcam Application

For more stable performance than the laptop webcam, the IP Webcam Android application can be used.

1. Install IP Webcam from the Google Play Store.
2. Connect both the phone and the laptop to the same Wi-Fi network.
3. Open the application, scroll to the bottom, and tap **Start server**.
4. The application will display a URL of the form `http://192.168.x.x:8080`.
5. The full video stream URL will be `http://192.168.x.x:8080/video`.

---

## Configuration

Before running the project, open `app_ip.py` and update the credential and URL constants near the top of the file.

```python
# Twilio configuration
TWILIO_ACCOUNT_SID   = "YOUR_TWILIO_ACCOUNT_SID"
TWILIO_AUTH_TOKEN    = "YOUR_TWILIO_AUTH_TOKEN"
TWILIO_WHATSAPP_FROM = "whatsapp:+14155238886"          # Twilio sandbox number
TWILIO_WHATSAPP_TO   = "whatsapp:+91XXXXXXXXXX"         # Recipient WhatsApp number

# Public URL for serving snapshot images (updated each time ngrok restarts)
ALERT_PUBLIC_BASE_URL = "https://YOUR-NGROK-SUBDOMAIN.ngrok-free.app"

# Local folder where snapshots are saved before being uploaded
ALERTS_DIR = "alerts"
```

It is good practice to avoid committing real credentials to version control. For deployments outside the academic context, environment variables or a separate secrets file should be used.

---

## Running the Project

The system requires three terminal windows to be running in parallel. Open all three before starting detection.

### Terminal 1 — Local HTTP Server for Snapshot Hosting

This serves the contents of the `alerts/` folder over HTTP on port 8000 so that Twilio can fetch the snapshot images.

```
cd Frontend\alerts
python -m http.server 8000
```

Expected output:

```
Serving HTTP on :: port 8000 (http://[::]:8000/) ...
```

### Terminal 2 — Ngrok Tunnel

This exposes the local HTTP server to the public internet through a temporary HTTPS URL.

```
ngrok http 8000
```

Expected output (the exact URL will differ):

```
Forwarding   https://abc123-xy.ngrok-free.app -> http://localhost:8000
```

Copy the `https://...ngrok-free.app` URL and paste it as the value of `ALERT_PUBLIC_BASE_URL` inside `app_ip.py`. Save the file before continuing.

Note: The free tier of Ngrok issues a new URL every time the tunnel is restarted, so the value in `app_ip.py` must be updated for each session.

### Terminal 3 — Main Application

```
cd Frontend
python app_ip.py
```

The Tkinter graphical interface will launch with the home screen, from which the user can register, log in, and access the detection controls.

---

## Usage

### 1. Registration and Login

On launch, the home screen presents two options:

- **Create Account** registers a new user. The credentials are stored in the `users` table of the `fire_detection_system` MySQL database.
- **Login** authenticates an existing user against the same database.

### 2. Selecting a Camera Source

After successful login, the detection control panel is displayed. Two camera sources are supported:

- **Laptop Camera** uses the built-in webcam.
- **Phone Camera (IP Webcam)** prompts for the IP Webcam URL, which should be entered in the form `http://192.168.x.x:8080/video`.

For sustained operation on a laptop without a GPU, the IP Webcam route is recommended because it produces less thermal load and lower latency than the built-in USB webcam.

### 3. Live Detection

Clicking **Start Live Detection** begins the inference loop. The video stream is rendered in the application window with bounding boxes drawn around each detection:

- Red box for fire
- Blue box for human
- White box for smoke

A status banner at the top of the window displays the camera identification when a fire event is detected.

Clicking **Stop Detection** ends the live feed and releases the camera.

### 4. Image Upload Mode

Selecting **Upload Image** opens a file picker. After choosing a `.jpg`, `.jpeg`, `.png`, or `.jfif` file, the selected image is processed through the YOLO model and the annotated result is displayed in the window.

### 5. WhatsApp Alerts

When fire is detected with sufficient confidence, the application performs the following actions automatically:

1. Captures the annotated frame and saves it to the `alerts/` directory with a timestamped filename.
2. Builds a public URL for the saved image using the `ALERT_PUBLIC_BASE_URL` value.
3. Sends a WhatsApp message through the Twilio API containing:
   - The annotated snapshot
   - The detection event type
   - The camera ID and name
   - The mapped physical location
   - The timestamp of the detection

A cooldown period prevents repeated alerts from being generated for the same continuous event.

---

## Model Performance

The performance figures below are taken from the held-out test set after training both YOLOv8-n and YOLOv9-s on approximately 10,000 annotated images split into 80 percent training, 10 percent validation, and 10 percent testing. Both models were trained at an input resolution of 640 by 640 pixels with a batch size of 16.

### Overall Performance

| Model     | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|-----------|-----------|--------|---------|--------------|
| YOLOv8-n  | 0.841     | 0.769  | 0.807   | 0.660        |
| YOLOv9-s  | 0.824     | 0.766  | 0.791   | 0.653        |

### Class-wise mAP@0.5

| Class | YOLOv8 | YOLOv9 |
|-------|--------|--------|
| Fire  | 0.981  | 0.982  |
| Smoke | 0.852  | 0.855  |
| Human | 0.588  | 0.536  |

### Inference Speed (Intel Core i5, 8 GB RAM, no dedicated GPU)

| Source       | YOLOv8 FPS | YOLOv9 FPS |
|--------------|------------|------------|
| IP Camera    | 15 to 18   | 14 to 16   |
| Laptop USB   | 8 to 10    | 7 to 9     |

The fire and smoke classes are detected reliably by both models. Human detection performance is comparatively lower, primarily due to occlusion by flames or smoke and the high pose variability typical of emergency scenes.

---

## Troubleshooting

**Database connection error**

Ensure that the MySQL service is running in XAMPP. Verify that the port specified in the `connect_db()` function in `app_ip.py` matches the actual port used by your MySQL service. Confirm that the `fire_detection_system` database has been imported via phpMyAdmin.

**Model file not found**

The application expects `best.pt` to be present in the same directory as `app_ip.py`. If the file is missing, copy it from the `Backend/` folder or retrain the model using the provided notebooks.

**WhatsApp alerts not received**

Confirm that the recipient number has joined the Twilio Sandbox using the join code. Verify that the `ALERT_PUBLIC_BASE_URL` value in `app_ip.py` matches the current Ngrok forwarding URL, since the URL changes on every restart of the free Ngrok tier. Check that the local HTTP server in Terminal 1 is running and that the `alerts/` folder exists. Inspect the Twilio console for delivery error codes.

**IP camera stream is laggy or unreachable**

Ensure that the phone and the laptop are connected to the same Wi-Fi network. Verify that the IP Webcam server is running by opening the URL directly in a browser. If the connection is unstable, restart the IP Webcam server.

**Laptop webcam overheats or freezes during long sessions**

This is a known limitation of the CPU-only configuration. Switching to the IP Webcam route is recommended for sustained operation.

**Module import errors**

Reinstall the dependencies inside the active virtual environment.

```
pip install --upgrade -r requirements.txt
```

---

## Future Enhancements

- Deployment on GPU-enabled or specialised edge hardware for higher frame rates
- Simultaneous processing of multiple camera feeds rather than one at a time
- Integration with thermal imaging for low-visibility scenarios
- Drone-based deployment for outdoor and forest fire monitoring
- Connection with building management systems and incident logging dashboards
- Additional notification channels such as email and SMS

---

## Sustainable Development Goals

This project is aligned with the following United Nations Sustainable Development Goals:

- **SDG 11: Sustainable Cities and Communities**, particularly Target 11.5 on reducing the adverse effects of disasters and Target 11.b on disaster risk reduction and resilience.
- **SDG 9: Industry, Innovation, and Infrastructure**, through the development of resilient and accessible safety infrastructure built on commodity hardware.

---

## Publication

The work has been accepted for presentation and publication at ICCCNet 2026, the 6th International Conference on Computing and Communication Networks.

- **Title:** Intelligent Fire, Smoke, and Human Detection with Location-Aware Alerts Using YOLOv8 and YOLOv9 on Edge Devices
- **Submission ID:** 844
- **Publisher:** Springer, Lecture Notes in Networks and Systems
- **Indexing:** SCOPUS, INSPEC, WTI Frankfurt eG, zbMATH, SCImago

---

## Authors

| Name                    | Registration Number |
|-------------------------|---------------------|
| Irena Nidhi             | RA2211031010008     |
| Saurabh Kumar Singh     | RA2211031010017     |

### Supervisor

Dr. M. Thenmozhi
Professor, Department of Networking and Communications
SRM Institute of Science and Technology, Kattankulathur

---

## Acknowledgments

The authors gratefully acknowledge the support and guidance received from the following at SRM Institute of Science and Technology:

- Dr. C. Muthamizhchelvan, Vice-Chancellor
- Dr. Leenus Jesu Martin M, Dean, College of Engineering and Technology
- Dr. Revathi Venkataraman, Chairperson, School of Computing
- Dr. M. Pushpalatha, Associate Chairperson, Computer Science
- Dr. M. Lakshmi, Head of Department, Networking and Communications
- Dr. B. Balakiruthiga, Faculty Advisor

The authors also acknowledge the developers of the Ultralytics YOLO framework, the Roboflow dataset platform, and the Twilio WhatsApp Business API for the open tools that made this project possible.

---

## License

This project has been developed as part of the academic curriculum at SRM Institute of Science and Technology, in partial fulfilment of the requirements for the degree of Bachelor of Technology in Computer Science and Engineering with specialisation in Information Technology. It is intended for academic and research purposes only.

Copyright 2026 Irena Nidhi and Saurabh Kumar Singh.

---

## Contact

- Irena Nidhi: in8581@srmist.edu.in / irenanidhi@gmail.com
- Saurabh Kumar Singh: ss4446@srmist.edu.in / meetsaurabhh@gmail.com
