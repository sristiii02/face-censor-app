# Face Censor App

A real-time, privacy-preserving webcam application built with Python and OpenCV that automatically detects faces and applies customizable visual obfuscation filters.

## Overview

This application captures live video streams, identifies facial regions using pre-trained Haar Cascade classifiers, and dynamically masks detected faces in real time to protect individual privacy.

## Features

- **Real-Time Face Detection:** Tracks single or multiple faces in live webcam feeds using OpenCV.
- **Dynamic Censor Modes:** Switch between privacy filters during execution via keyboard controls:
  - `B` — Gaussian Blur
  - `P` — Pixelation (Mosaic)
  - `X` — Solid Black Overlay
  - `O` — Original Feed (Unfiltered)
  - `Q` — Terminate Application

## Tech Stack

- **Language:** Python 3
- **Libraries:** OpenCV (`opencv-python`), NumPy

## Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd face-censor-app
   ```

2. **Install dependencies:**
   ```bash
   pip3 install opencv-python numpy
   ```

3. **Run the application:**
   ```bash
   python3 webcam_censor.py
   ```
