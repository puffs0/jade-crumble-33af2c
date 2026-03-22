# Audio Visualization - Video Emotion Analysis

A multimodal video emotion analysis tool that combines visual, audio, and text analysis with LLM-powered emotion recognition.

## Project Structure

```
音频可视化/
├── src/                          # Core analysis code
│   ├── __init__.py
│   ├── analyzer.py               # Main analysis entry
│   ├── fusion_engine.py           # Fusion engine + LLM verification
│   ├── audio_processor.py         # Audio processing
│   ├── text_analyzer.py           # Text processing
│   └── visual_analyzer.py         # Visual processing (backup)
│
├── ui/                           # UI display module
│   ├── __init__.py
│   ├── server.py                 # Web server
│   └── templates/
│       └── emotion_ui.html       # Frontend page
│
├── data/                         # Data directory
│   ├── videos/                   # Original videos
│   ├── output/                   # Processing results (JSON)
│   │   ├── final_emotions.json
│   │   └── multimodal.json
│   └── cache/
│       └── llm_cache.json        # LLM cache
│
├── config.yaml                   # Configuration file
├── run_analysis.py               # Run analysis script
├── run_ui.py                     # Run UI server script
└── README.md                     # This file
```

## Installation

Install required dependencies:

```bash
pip install numpy torch librosa opencv-python transformers starlette uvicorn pyyaml
```

## Usage

### 1. Run Analysis

Process a video file:

```bash
python run_analysis.py --video data/videos/your_video.mp4
```

Or auto-detect video:

```bash
python run_analysis.py
```

### 2. Run UI Server

Start the web UI to view results:

```bash
python run_ui.py
```

Then open browser at: http://127.0.0.1:8765

### 3. Options

Analysis options:
- `--video`: Path to video file (default: auto-detect)
- `--config`: Path to config file (default: config.yaml)
- `--skip-analysis`: Skip analysis, just run server

UI options:
- `--host`: Server host (default: 127.0.0.1)
- `--port`: Server port (default: 8765)
- `--video`: Video file to serve

## Configuration

Edit `config.yaml` to customize:

- **LLM Settings**: Enable/disable LLM, set API keys, model parameters
- **Audio Processing**: Sample rate, chunk size
- **Text Processing**: Whisper model, SRT path
- **Visual Processing**: FPS, batch size
- **Fusion Weights**: Adjust modality weights

## Output

Results are saved to `data/output/`:
- `final_emotions.json` - Per-second emotion timeline
- `multimodal.json` - Metadata and multimodal data
