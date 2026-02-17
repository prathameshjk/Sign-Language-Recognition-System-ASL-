🤟 Sign Language Recognition System (ASL)

A Deep Learning based American Sign Language (ASL) Recognition System that detects and classifies hand gestures in real-time using a Convolutional Neural Network (CNN) and OpenCV.


📌 Project Overview

This project trains a CNN model on the ASL Alphabet dataset containing 29 classes (A–Z + del, nothing, space).  
The trained model is saved as `asl_model.keras` and used for real-time prediction using a webcam.


🛠 Tech Stack

- Python
- TensorFlow / Keras
- OpenCV
- NumPy


📂 Project Structure

Sign-Language-Recognition/
│
├── train_model.py
├── live_detect.py
├── view.py
├── asl_model.keras
├── requirements.txt
├── README.md
└── .gitignore

