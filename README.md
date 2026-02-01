# OnlyMe - Privacy Face Recognition

Ever been on a video call in a coffee shop and worried about strangers walking into frame? Or streaming from home when a family member or roommate unexpectedly enters the room? OnlyMe solves this by recognizing your face and keeping only you visible - background gets blurred, and any unrecognized face is automatically blocked in real-time.

## What It Does

| Element | Effect |
|---------|--------|
| Your Face | Shown clearly with green indicator |
| Background | Completely blurred (bokeh effect) |
| Strangers | Face automatically blocked |

## Features

- **Face Recognition** - Uses LBPH (Local Binary Pattern Histogram) to identify you
- **Background Blur** - Professional bokeh effect like smartphone portrait mode
- **Stranger Blocking** - Automatically blurs/pixelates unrecognized faces
- **Real-time Processing** - Smooth 30+ FPS performance
- **Adjustable Settings** - Control blur intensity, recognition strictness
- **Screenshot Capture** - Save privacy-protected images

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/OnlyMe.git
cd OnlyMe

# Install dependencies
pip install opencv-contrib-python numpy
```

## Usage

```bash
python onlyme.py
```

## Controls

- `Q` - Quit
- `B` - Switch between blur/pixelate
- `I` - Toggle face box indicators
- `S` - Screenshot
- Sliders to adjust blur and recognition threshold

## How it works

1. **Face Detection** - Haar Cascade classifier detects all faces in frame
2. **Face Recognition** - LBPH algorithm identifies if face matches the owner
3. **Background Blur** - Gaussian blur applied to entire background
4. **Owner Masking** - Smooth elliptical mask keeps owner sharp
5. **Stranger Blocking** - Additional blur applied to unrecognized faces

## Project Structure

```
OnlyMe/
├── onlyme.py        # Main app
├── trainer/
│   └── trainer.yml  # Trained model
├── requirements.txt
├── .gitignore
└── README.md
```

## Training Your Own Face

The included `trainer.yml` is pre-trained with my face. To train with your own:

1. Collect 20-30 images of your face
2. Use OpenCV's LBPH trainer to create a new `trainer.yml`
3. Replace the file in the `trainer/` folder

## Requirements

- Python 3.8+
- opencv-contrib-python
- numpy
- Webcam

## Use Cases

- **Streaming** - Keep your identity visible, blur bystanders
- **Video Calls** - Privacy in public spaces (cafes, airports)
- **Screen Recording** - Protect others' privacy in tutorials
- **Content Creation** - Professional privacy-focused videos

## License

MIT License

## Author

Ayush Jain
