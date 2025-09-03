# Wav2Lip Setup Guide

## Overview
Your RAG system has been successfully updated to use Wav2Lip instead of MediaPipe for much better lip-sync quality.

## What Changed
- ✅ **Removed**: MediaPipe-based lip-sync implementation
- ✅ **Added**: Wav2Lip-based lip-sync implementation
- ✅ **Updated**: Dependencies in requirements.txt
- ✅ **Updated**: App.py to use new Wav2Lip system

## Installation Steps

### 1. Install New Dependencies
```bash
pip install -r requirements.txt
```

### 2. Install FFmpeg (Required for video processing)
**Windows:**
```bash
# Using Windows Package Manager (recommended)
winget install ffmpeg

# Or using Chocolatey
choco install ffmpeg

# Or download from https://ffmpeg.org/download.html
```

**Linux:**
```bash
sudo apt update
sudo apt install ffmpeg
```

**macOS:**
```bash
brew install ffmpeg
```

### 3. Verify Installation
Run your app:
```bash
streamlit run app.py
```

## How It Works Now

### Before (MediaPipe):
- Real-time lip-sync animation
- Basic mouth movement simulation
- Limited accuracy

### After (Wav2Lip):
- High-quality lip-sync video generation
- Audio-driven mouth animation
- Much more accurate lip synchronization
- Generates actual video files with lip-sync

## Usage

1. **Enable Lip Sync**: Check the "Enable Lip Sync" checkbox in the sidebar
2. **Test**: Click "Test Lip Sync" to generate a sample video
3. **Chat**: Use the chat interface - when you click the 🔊 button, it will:
   - Generate TTS audio
   - Create a lip-sync video using Wav2Lip
   - Display the video in the avatar area

## Features

- **High Quality**: Much better lip-sync accuracy than MediaPipe
- **Audio-Driven**: Uses actual audio features for mouth animation
- **Video Output**: Generates actual MP4 videos with lip-sync
- **Avatar Support**: Works with your existing avatar images
- **TTS Integration**: Seamlessly integrates with your TTS system

## Troubleshooting

### Common Issues:

1. **FFmpeg not found**: Make sure FFmpeg is installed and in your PATH
2. **CUDA errors**: The system will fall back to CPU if CUDA is not available
3. **Face detection issues**: Make sure your avatar image has a clear face

### Performance Notes:
- First run may be slower as models are downloaded
- Video generation takes a few seconds depending on audio length
- Generated videos are cached in temporary files

## File Structure
```
RAG/
├── app.py                    # Updated to use Wav2Lip
├── wav2lip_lipsync.py       # New Wav2Lip implementation
├── requirements.txt          # Updated dependencies
└── WAV2LIP_SETUP.md         # This guide
```

## Next Steps
1. Install the new dependencies
2. Test the lip-sync functionality
3. Enjoy much better avatar lip-sync quality!

The system is now ready to use with Wav2Lip for superior lip-sync results.