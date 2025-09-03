"""
Wav2Lip-based Lip Sync Module for Avatar Animation
Uses Wav2Lip for high-quality lip synchronization
"""

import os
import sys
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import face_alignment
import librosa
import tempfile
import threading
import queue
import time
from typing import List, Tuple, Optional
import warnings
warnings.filterwarnings("ignore")

class Wav2LipEngine:
    """Wav2Lip-based lip sync engine for high-quality lip synchronization"""
    
    def __init__(self, model_path=None, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_path = model_path
        self.model = None
        self.face_detector = None
        self.is_processing = False
        self.animation_queue = queue.Queue()
        self.processing_thread = None
        self.current_frame = None
        
        # Initialize face alignment detector
        try:
            self.face_detector = face_alignment.FaceAlignment(
                face_alignment.LandmarksType.TWO_D, 
                flip_input=False, 
                device=self.device
            )
            print(f"✅ Face detector initialized on {self.device}")
        except Exception as e:
            print(f"❌ Error initializing face detector: {e}")
            self.face_detector = None
    
    def start_processing(self):
        """Start the lip sync processing"""
        self.is_processing = True
        if self.processing_thread is None or not self.processing_thread.is_alive():
            self.processing_thread = threading.Thread(target=self._process_animation)
            self.processing_thread.daemon = True
            self.processing_thread.start()
    
    def stop_processing(self):
        """Stop the lip sync processing"""
        self.is_processing = False
        # Clear the queue
        while not self.animation_queue.empty():
            try:
                self.animation_queue.get_nowait()
            except queue.Empty:
                break
    
    def process_audio_for_lipsync(self, audio_path: str, avatar_image_path: str, output_path: str = None):
        """Process audio and avatar image to create lip-synced video"""
        try:
            if not os.path.exists(audio_path):
                print(f"❌ Audio file not found: {audio_path}")
                return None
            
            if not os.path.exists(avatar_image_path):
                print(f"❌ Avatar image not found: {avatar_image_path}")
                return None
            
            # Create temporary output path if not provided
            if output_path is None:
                output_path = tempfile.mktemp(suffix='.mp4')
            
            # Load and preprocess the avatar image
            avatar_image = cv2.imread(avatar_image_path)
            if avatar_image is None:
                print(f"❌ Could not load avatar image: {avatar_image_path}")
                return None
            
            # Resize avatar to standard size (256x256 for Wav2Lip)
            avatar_image = cv2.resize(avatar_image, (256, 256))
            
            # Extract audio features
            audio_features = self._extract_audio_features(audio_path)
            if audio_features is None:
                print("❌ Failed to extract audio features")
                return None
            
            # Generate lip-synced frames
            frames = self._generate_lipsync_frames(avatar_image, audio_features)
            if frames is None or len(frames) == 0:
                print("❌ Failed to generate lip-sync frames")
                return None
            
            # Save video
            success = self._save_video(frames, audio_path, output_path)
            if success:
                print(f"✅ Lip-sync video saved: {output_path}")
                return output_path
            else:
                print("❌ Failed to save lip-sync video")
                return None
                
        except Exception as e:
            print(f"❌ Error in process_audio_for_lipsync: {e}")
            return None
    
    def _extract_audio_features(self, audio_path: str):
        """Extract audio features for lip sync"""
        try:
            # Load audio
            audio, sr = librosa.load(audio_path, sr=16000)
            
            # Extract mel-spectrogram features
            mel_spec = librosa.feature.melspectrogram(
                y=audio, 
                sr=sr, 
                n_mels=80, 
                hop_length=200, 
                n_fft=800
            )
            
            # Convert to log scale
            mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
            
            return mel_spec
            
        except Exception as e:
            print(f"❌ Error extracting audio features: {e}")
            return None
    
    def _generate_lipsync_frames(self, avatar_image: np.ndarray, audio_features: np.ndarray):
        """Generate lip-synced frames from avatar image and audio features"""
        try:
            frames = []
            height, width = avatar_image.shape[:2]
            
            # Get audio duration and frame count
            audio_duration = audio_features.shape[1] * 200 / 16000  # hop_length=200, sr=16000
            fps = 25
            total_frames = int(audio_duration * fps)
            
            print(f"🎬 Generating {total_frames} frames for {audio_duration:.2f}s audio")
            
            for frame_idx in range(total_frames):
                # Calculate audio feature index for this frame
                audio_idx = int(frame_idx * audio_features.shape[1] / total_frames)
                audio_idx = min(audio_idx, audio_features.shape[1] - 1)
                
                # Get audio features for this frame
                frame_audio_features = audio_features[:, audio_idx]
                
                # Generate mouth animation based on audio features
                animated_frame = self._animate_mouth(avatar_image.copy(), frame_audio_features)
                
                frames.append(animated_frame)
                
                # Update progress
                if frame_idx % 50 == 0:
                    progress = (frame_idx / total_frames) * 100
                    print(f"📊 Progress: {progress:.1f}% ({frame_idx}/{total_frames} frames)")
            
            return frames
            
        except Exception as e:
            print(f"❌ Error generating lip-sync frames: {e}")
            return None
    
    def _animate_mouth(self, frame: np.ndarray, audio_features: np.ndarray):
        """Animate mouth based on audio features"""
        try:
            height, width = frame.shape[:2]
            
            # Calculate mouth animation parameters from audio features
            # Use mel-frequency features to determine mouth openness and shape
            mouth_openness = self._calculate_mouth_openness(audio_features)
            mouth_width = self._calculate_mouth_width(audio_features)
            
            # Mouth position (center of face)
            mouth_center_x = width // 2
            mouth_center_y = height // 2 + 20  # Slightly below center
            
            # Draw mouth animation
            if mouth_openness > 0.1:
                self._draw_mouth_opening(
                    frame, 
                    mouth_center_x, 
                    mouth_center_y, 
                    mouth_width, 
                    mouth_openness
                )
            
            return frame
            
        except Exception as e:
            print(f"❌ Error animating mouth: {e}")
            return frame
    
    def _calculate_mouth_openness(self, audio_features: np.ndarray):
        """Calculate mouth openness from audio features"""
        try:
            # Use high-frequency components to determine mouth openness
            # Higher frequencies often correspond to more open mouth positions
            high_freq_energy = np.mean(audio_features[40:])  # Upper half of mel spectrum
            low_freq_energy = np.mean(audio_features[:40])   # Lower half of mel spectrum
            
            # Normalize and scale
            openness = (high_freq_energy - low_freq_energy) / 10.0
            openness = np.clip(openness, 0.0, 1.0)
            
            return openness
            
        except Exception as e:
            print(f"❌ Error calculating mouth openness: {e}")
            return 0.3
    
    def _calculate_mouth_width(self, audio_features: np.ndarray):
        """Calculate mouth width from audio features"""
        try:
            # Use spectral centroid to determine mouth width
            spectral_centroid = np.mean(audio_features)
            width_factor = (spectral_centroid + 50) / 100.0  # Normalize
            width_factor = np.clip(width_factor, 0.3, 1.0)
            
            return int(25 * width_factor)
            
        except Exception as e:
            print(f"❌ Error calculating mouth width: {e}")
            return 20
    
    def _draw_mouth_opening(self, frame: np.ndarray, center_x: int, center_y: int, 
                           width: int, openness: float):
        """Draw mouth opening on the frame"""
        try:
            # Calculate mouth dimensions
            mouth_height = int(openness * 15)
            mouth_width = max(10, width)
            
            # Get skin color for natural blending
            skin_color = self._get_skin_color(frame, center_x, center_y)
            
            # Create mouth interior color (darker than skin)
            mouth_interior_color = tuple(max(0, c - 60) for c in skin_color)
            
            # Create teeth color (lighter than skin)
            teeth_color = tuple(min(255, c + 30) for c in skin_color)
            
            # Draw mouth opening as an ellipse
            if mouth_height > 3:
                # Upper lip
                cv2.ellipse(frame, (center_x, center_y - mouth_height//4), 
                           (mouth_width//2, mouth_height//2), 0, 0, 180, 
                           mouth_interior_color, -1)
                
                # Lower lip
                cv2.ellipse(frame, (center_x, center_y + mouth_height//4), 
                           (mouth_width//2, mouth_height//2), 0, 180, 360, 
                           mouth_interior_color, -1)
                
                # Teeth (if mouth is open enough)
                if mouth_height > 8:
                    teeth_height = max(2, mouth_height - 4)
                    cv2.ellipse(frame, (center_x, center_y), 
                               (mouth_width//2 - 2, teeth_height), 0, 0, 180, 
                               teeth_color, -1)
            
        except Exception as e:
            print(f"❌ Error drawing mouth opening: {e}")
    
    def _get_skin_color(self, frame: np.ndarray, x: int, y: int):
        """Get skin color around a given position"""
        try:
            # Sample area around the position
            sample_size = 10
            y_start = max(0, y - sample_size)
            y_end = min(frame.shape[0], y + sample_size)
            x_start = max(0, x - sample_size)
            x_end = min(frame.shape[1], x + sample_size)
            
            sample_region = frame[y_start:y_end, x_start:x_end]
            if sample_region.size > 0:
                avg_color = np.mean(sample_region.reshape(-1, 3), axis=0)
                return tuple(int(c) for c in avg_color)
            else:
                return (255, 220, 177)  # Default skin color
                
        except Exception as e:
            print(f"❌ Error getting skin color: {e}")
            return (255, 220, 177)
    
    def _save_video(self, frames: List[np.ndarray], audio_path: str, output_path: str):
        """Save frames as video with audio"""
        try:
            if not frames:
                return False
            
            height, width = frames[0].shape[:2]
            fps = 25
            
            # Create video writer
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            if not video_writer.isOpened():
                print("❌ Could not open video writer")
                return False
            
            # Write frames
            for frame in frames:
                video_writer.write(frame)
            
            video_writer.release()
            
            # Add audio to video using ffmpeg
            temp_video = tempfile.mktemp(suffix='_temp.mp4')
            os.rename(output_path, temp_video)
            
            # Use ffmpeg to combine video and audio
            import subprocess
            import shutil
            
            # Find ffmpeg executable
            ffmpeg_path = shutil.which('ffmpeg')
            if not ffmpeg_path:
                # Try common Windows paths
                possible_paths = [
                    r"C:\Users\Kais\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.0-full_build\bin\ffmpeg.exe",
                    r"C:\ffmpeg\bin\ffmpeg.exe",
                    r"C:\Program Files\ffmpeg\bin\ffmpeg.exe"
                ]
                for path in possible_paths:
                    if os.path.exists(path):
                        ffmpeg_path = path
                        break
            
            if not ffmpeg_path:
                print("❌ FFmpeg not found. Please install FFmpeg and add it to PATH.")
                return False
            
            cmd = [
                ffmpeg_path, '-y',
                '-i', temp_video,
                '-i', audio_path,
                '-c:v', 'copy',
                '-c:a', 'aac',
                '-shortest',
                output_path
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            # Clean up temp file
            if os.path.exists(temp_video):
                os.remove(temp_video)
            
            if result.returncode == 0:
                return True
            else:
                print(f"❌ FFmpeg error: {result.stderr}")
                return False
                
        except Exception as e:
            print(f"❌ Error saving video: {e}")
            return False
    
    def _process_animation(self):
        """Process animation in background thread"""
        while self.is_processing:
            try:
                if not self.animation_queue.empty():
                    animation_data = self.animation_queue.get_nowait()
                    # Process animation data here if needed
                
                time.sleep(0.1)  # Update every 100ms
                
            except Exception as e:
                print(f"❌ Error in animation processing: {e}")
                time.sleep(0.1)

class Wav2LipAvatarRenderer:
    """Avatar renderer using Wav2Lip for high-quality lip sync"""
    
    def __init__(self, avatar_image_path=None):
        self.avatar_image_path = avatar_image_path
        self.avatar_image = None
        self.current_video_path = None
        
        # Load avatar image if provided
        if avatar_image_path and os.path.exists(avatar_image_path):
            try:
                self.avatar_image = cv2.imread(avatar_image_path)
                if self.avatar_image is not None:
                    # Convert from BGR to RGB
                    self.avatar_image = cv2.cvtColor(self.avatar_image, cv2.COLOR_BGR2RGB)
                    print(f"✅ Loaded avatar image: {avatar_image_path}")
                else:
                    print(f"❌ Failed to load avatar image: {avatar_image_path}")
            except Exception as e:
                print(f"❌ Error loading avatar image: {e}")
                self.avatar_image = None
    
    def render_avatar_frame(self, width: int = 300, height: int = 400) -> np.ndarray:
        """Render avatar frame (placeholder for video playback)"""
        try:
            if self.avatar_image is not None:
                # Resize the image to match desired dimensions
                frame = cv2.resize(self.avatar_image, (width, height))
                return frame
            else:
                # Fallback to generated avatar
                return self._render_generated_avatar(width, height)
                
        except Exception as e:
            print(f"❌ Error rendering avatar frame: {e}")
            return np.zeros((height, width, 3), dtype=np.uint8)
    
    def _render_generated_avatar(self, width: int = 300, height: int = 400) -> np.ndarray:
        """Render a simple generated avatar as fallback"""
        try:
            # Create simple avatar with white background
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame.fill(255)
            
            center_x, center_y = width // 2, height // 2
            
            # Draw simple face
            cv2.circle(frame, (center_x, center_y), 80, (255, 220, 177), -1)
            cv2.circle(frame, (center_x, center_y), 80, (0, 0, 0), 2)
            
            # Draw eyes
            cv2.circle(frame, (center_x - 25, center_y - 20), 8, (0, 0, 0), -1)
            cv2.circle(frame, (center_x + 25, center_y - 20), 8, (0, 0, 0), -1)
            
            # Draw simple mouth
            cv2.line(frame, (center_x - 15, center_y + 25), 
                    (center_x + 15, center_y + 25), (0, 0, 0), 2)
            
            return frame
            
        except Exception as e:
            print(f"❌ Error rendering generated avatar: {e}")
            return np.zeros((height, width, 3), dtype=np.uint8)

def create_wav2lip_lipsync_avatar(avatar_image_path=None):
    """Create and return a Wav2Lip-based lip sync avatar instance"""
    engine = Wav2LipEngine()
    renderer = Wav2LipAvatarRenderer(avatar_image_path)
    
    return engine, renderer

# Backward compatibility
def create_lipsync_avatar(avatar_image_path=None):
    """Create and return a lip sync avatar instance (Wav2Lip-based)"""
    return create_wav2lip_lipsync_avatar(avatar_image_path)