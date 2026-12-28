
# AI Hand Gesture Recognition

## Project Overview

AI Hand Gesture Recognition is a real-time computer
vision application that detects and recognizes basic
hand gestures using a webcam.

The system identifies four basic gestures:
- Open Hand
- Fist
- Thumbs Up
- Victory / Peace

## Technologies Used

- Python
- OpenCV
- MediaPipe
- NumPy
- Pytest

## How It Works

1. OpenCV captures live webcam video.
2. MediaPipe detects 21 hand landmarks.
3. A rule-based classifier analyzes finger positions.
4. The system identifies the hand gesture.
5. The detected gesture is displayed in real time.

A majority-voting mechanism is used to make
gesture predictions more stable.

## Project Structure

```text
AI-Hand-Gesture-Recognition/
├── src/
│   ├── app.py
│   └── gesture.py
├── tests/
├── screenshots/
├── demo/
├── README.md
└── requirements.txt
```

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd AI-Hand-Gesture-Recognition
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
python src/app.py
```

## Supported Gestures

| Gesture | Recognition |
|---|---|
| Open Hand | OPEN HAND |
| Fist | FIST |
| Thumbs Up | THUMBS UP |
| Victory | VICTORY / PEACE |

## Controls

- S: Capture screenshot
- Q: Quit application

## Testing

Run the unit tests:

```bash
python -m pytest -v
```

## Screenshots

See the screenshots folder for actual
webcam recognition results.

## Demo Video

Add your working demo video link here.

## Technology Explanation

This project combines MediaPipe hand landmark
detection with a Python rule-based classifier.
MediaPipe identifies 21 landmarks on the hand,
while the classifier analyzes landmark positions
to identify the gestures.

OpenCV handles webcam capture and visualization.

## Author

Sanjana Chinta

## Project Type

Artificial Intelligence / Computer Vision
