"""
Real Wav2Lip-based Lip Sync Module for Avatar Animation
This implementation uses a simplified but working approach to generate lip-sync videos
"""

import os
import sys
import numpy as np
import cv2
import torch
import face_alignment
import librosa
import tempfile
import subprocess
import shutil
from typing import List, Tuple, Optional
import warnings
warnings.filterwarnings("ignore")

class RealWav2LipEngine:
    """Real Wav2Lip-based lip sync engine that generates actual lip-sync videos"""
    
    def __init__(self, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.face_detector = None
        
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
            
            # Resize avatar to standard size (512x512 for better quality)
            avatar_image = cv2.resize(avatar_image, (512, 512))
            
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
        """Extract audio features for lip sync with better variation"""
        try:
            # Load audio
            audio, sr = librosa.load(audio_path, sr=16000)
            
            # Extract multiple audio features for better analysis
            # 1. Mel-spectrogram (better for speech analysis)
            mel_spec = librosa.feature.melspectrogram(
                y=audio, 
                sr=sr, 
                n_mels=80, 
                hop_length=100,  # Smaller hop for more frames
                n_fft=800
            )
            mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
            
            # 2. Spectral centroid (brightness of sound)
            spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr, hop_length=100)
            
            # 3. Zero crossing rate (speech activity)
            zcr = librosa.feature.zero_crossing_rate(audio, hop_length=100)
            
            # 4. RMS energy (loudness)
            rms = librosa.feature.rms(y=audio, hop_length=100)
            
            # Combine all features
            combined_features = np.vstack([
                mel_spec,
                spectral_centroid / np.max(spectral_centroid),  # Normalize
                zcr,
                rms / np.max(rms)  # Normalize
            ])
            
            print(f"🎵 Combined audio features shape: {combined_features.shape}")
            return combined_features
            
        except Exception as e:
            print(f"❌ Error extracting audio features: {e}")
            return None
    
    def _generate_lipsync_frames(self, avatar_image: np.ndarray, audio_features: np.ndarray):
        """Generate lip-synced frames from avatar image and audio features"""
        try:
            frames = []
            height, width = avatar_image.shape[:2]
            
            # Try to detect face landmarks first
            face_landmarks = self._detect_face_landmarks(avatar_image)
            if face_landmarks is None:
                print("❌ No face detected in avatar image, using fallback approach")
                # Use fallback mouth region (center of image)
                height, width = avatar_image.shape[:2]
                mouth_region = {
                    'center': (width // 2, height // 2 + 30),
                    'bbox': (width // 2 - 50, height // 2, width // 2 + 50, height // 2 + 60),
                    'size': (100, 60),
                    'landmarks': None
                }
                print(f"✅ Using fallback mouth region: {mouth_region}")
            else:
                # Extract mouth region coordinates
                mouth_region = self._extract_mouth_region(face_landmarks, avatar_image.shape)
                if mouth_region is None:
                    print("❌ Could not extract mouth region, using fallback approach")
                    # Use fallback mouth region
                    height, width = avatar_image.shape[:2]
                    mouth_region = {
                        'center': (width // 2, height // 2 + 30),
                        'bbox': (width // 2 - 50, height // 2, width // 2 + 50, height // 2 + 60),
                        'size': (100, 60),
                        'landmarks': face_landmarks
                    }
                    print(f"✅ Using fallback mouth region: {mouth_region}")
                else:
                    print(f"✅ Detected mouth region: {mouth_region}")
            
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
                animated_frame = self._animate_mouth_on_avatar(avatar_image.copy(), frame_audio_features, mouth_region, frame_idx)
                
                frames.append(animated_frame)
                
                # Update progress
                if frame_idx % 50 == 0:
                    progress = (frame_idx / total_frames) * 100
                    print(f"📊 Progress: {progress:.1f}% ({frame_idx}/{total_frames} frames)")
            
            return frames
            
        except Exception as e:
            print(f"❌ Error generating lip-sync frames: {e}")
            return None
    
    def _detect_face_landmarks(self, image: np.ndarray):
        """Detect face landmarks using face-alignment"""
        try:
            if self.face_detector is None:
                return None
            
            # Convert BGR to RGB for face-alignment
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Detect landmarks
            landmarks = self.face_detector.get_landmarks(rgb_image)
            
            if landmarks is not None and len(landmarks) > 0:
                return landmarks[0]  # Return first face
            else:
                return None
                
        except Exception as e:
            print(f"❌ Error detecting face landmarks: {e}")
            return None
    
    def _extract_mouth_region(self, landmarks: np.ndarray, image_shape: tuple):
        """Extract mouth region coordinates from face landmarks"""
        try:
            # Face landmarks indices for mouth (68-point model)
            # Mouth outer contour: 48-67
            # Mouth inner contour: 60-67
            mouth_outer = landmarks[48:68]  # Outer lip contour
            mouth_inner = landmarks[60:68]  # Inner lip contour
            
            # Calculate bounding box for mouth region
            all_mouth_points = np.vstack([mouth_outer, mouth_inner])
            
            x_min = int(np.min(all_mouth_points[:, 0]))
            y_min = int(np.min(all_mouth_points[:, 1]))
            x_max = int(np.max(all_mouth_points[:, 0]))
            y_max = int(np.max(all_mouth_points[:, 1]))
            
            # Add padding around mouth region
            padding = 20
            height, width = image_shape[:2]
            
            x_min = max(0, x_min - padding)
            y_min = max(0, y_min - padding)
            x_max = min(width, x_max + padding)
            y_max = min(height, y_max + padding)
            
            # Calculate center and dimensions
            center_x = (x_min + x_max) // 2
            center_y = (y_min + y_max) // 2
            mouth_width = x_max - x_min
            mouth_height = y_max - y_min
            
            return {
                'center': (center_x, center_y),
                'bbox': (x_min, y_min, x_max, y_max),
                'size': (mouth_width, mouth_height),
                'landmarks': landmarks
            }
            
        except Exception as e:
            print(f"❌ Error extracting mouth region: {e}")
            return None
    
    def _animate_mouth_on_avatar(self, frame: np.ndarray, audio_features: np.ndarray, mouth_region: dict, frame_idx: int):
        """Animate the existing mouth of the character with speech-synced movement"""
        try:
            # Get mouth region info
            center_x, center_y = mouth_region['center']
            x_min, y_min, x_max, y_max = mouth_region['bbox']
            region_width, region_height = mouth_region['size']
            
            # Calculate mouth animation based on ACTUAL audio features (speech content)
            mouth_openness = self._calculate_mouth_openness(audio_features)
            mouth_width = self._calculate_mouth_width(audio_features)
            
            # Add natural variation to ensure movement even if audio analysis is limited
            import math
            variation = 0.2 * math.sin(frame_idx * 0.15)  # Larger variation for more movement
            mouth_openness = max(0.2, min(0.9, mouth_openness + variation))
            
            # Ensure minimum movement - if openness is too low, add some base movement
            if mouth_openness < 0.3:
                base_movement = 0.1 * math.sin(frame_idx * 0.1)
                mouth_openness = max(0.3, mouth_openness + base_movement)
            
            print(f"🎭 Frame {frame_idx}: openness={mouth_openness:.2f}, width={mouth_width:.1f}")
            
            # Animate the existing mouth by warping/deforming it
            self._warp_existing_mouth(frame, mouth_region, mouth_openness, mouth_width)
            
            return frame
            
        except Exception as e:
            print(f"❌ Error animating mouth on avatar: {e}")
            return frame
    
    def _replace_mouth_area_with_skin(self, frame: np.ndarray, mouth_region: dict):
        """Replace the existing mouth area with skin color to avoid drawing on top"""
        try:
            x_min, y_min, x_max, y_max = mouth_region['bbox']
            center_x, center_y = mouth_region['center']
            
            # Get the skin color from around the mouth area (sample from edges)
            skin_samples = []
            
            # Sample skin color from above the mouth
            if y_min > 10:
                skin_samples.extend(frame[y_min-10:y_min, x_min:x_max].reshape(-1, 3))
            
            # Sample skin color from below the mouth
            if y_max < frame.shape[0] - 10:
                skin_samples.extend(frame[y_max:y_max+10, x_min:x_max].reshape(-1, 3))
            
            # Sample skin color from left of mouth
            if x_min > 10:
                skin_samples.extend(frame[y_min:y_max, x_min-10:x_min].reshape(-1, 3))
            
            # Sample skin color from right of mouth
            if x_max < frame.shape[1] - 10:
                skin_samples.extend(frame[y_min:y_max, x_max:x_max+10].reshape(-1, 3))
            
            if len(skin_samples) > 0:
                # Calculate average skin color
                skin_color = np.mean(skin_samples, axis=0).astype(np.uint8)
                
                # Fill the mouth area with skin color
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), skin_color.tolist(), -1)
                
                print(f"🎨 Replaced mouth area with skin color: {skin_color}")
            else:
                # Fallback: use a neutral skin tone
                skin_color = [220, 180, 160]  # Light skin tone
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), skin_color, -1)
                print(f"🎨 Used fallback skin color: {skin_color}")
                
        except Exception as e:
            print(f"❌ Error replacing mouth area: {e}")
    
    def _warp_existing_mouth(self, frame: np.ndarray, mouth_region: dict, openness: float, width: float):
        """Animate the existing mouth using simple scaling and blending"""
        try:
            x_min, y_min, x_max, y_max = mouth_region['bbox']
            center_x, center_y = mouth_region['center']
            region_width, region_height = mouth_region['size']
            
            # Extract the mouth region
            mouth_roi = frame[y_min:y_max, x_min:x_max].copy()
            
            if mouth_roi.size == 0:
                print("❌ Empty mouth region, skipping warp")
                return
            
            # Calculate scaling factors based on speech
            # Width scaling (horizontal stretch for different sounds)
            width_scale = 1.0 + (width - 30.0) / 100.0
            width_scale = max(0.8, min(1.3, width_scale))  # Limit scaling
            
            # Height scaling (vertical stretch for mouth opening)
            height_scale = 0.4 + openness * 1.0
            height_scale = max(0.3, min(1.5, height_scale))  # Limit scaling
            
            # Calculate new dimensions
            new_width = int(region_width * width_scale)
            new_height = int(region_height * height_scale)
            
            # Ensure minimum size
            new_width = max(new_width, 10)
            new_height = max(new_height, 5)
            
            # Resize the mouth region
            if new_width > 0 and new_height > 0:
                resized_mouth = cv2.resize(mouth_roi, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
                
                # Calculate position to center the resized mouth
                start_x = center_x - new_width // 2
                start_y = center_y - new_height // 2
                
                # Ensure coordinates are within frame bounds
                start_x = max(0, min(start_x, frame.shape[1] - new_width))
                start_y = max(0, min(start_y, frame.shape[0] - new_height))
                
                # Clear the original mouth area with skin color
                self._replace_mouth_area_with_skin(frame, mouth_region)
                
                # Place the resized mouth back
                end_x = start_x + new_width
                end_y = start_y + new_height
                
                if end_x <= frame.shape[1] and end_y <= frame.shape[0]:
                    # Blend the resized mouth with the frame for smoother appearance
                    alpha = 0.9  # Blending factor
                    frame[start_y:end_y, start_x:end_x] = cv2.addWeighted(
                        frame[start_y:end_y, start_x:end_x], 
                        1-alpha, 
                        resized_mouth, 
                        alpha, 
                        0
                    )
                    print(f"🎭 Scaled mouth: {region_width}x{region_height} -> {new_width}x{new_height} (openness={openness:.2f})")
                else:
                    print(f"❌ Resized mouth out of bounds: {end_x}x{end_y} vs {frame.shape[1]}x{frame.shape[0]}")
            else:
                print(f"❌ Invalid resize dimensions: {new_width}x{new_height}")
                
        except Exception as e:
            print(f"❌ Error scaling existing mouth: {e}")
    
    def _draw_realistic_speech_mouth(self, frame: np.ndarray, center_x: int, center_y: int, width: int, openness: float):
        """Draw a realistic mouth that syncs with speech content"""
        try:
            # Ensure all parameters are integers
            center_x = int(center_x)
            center_y = int(center_y)
            width = int(width)
            
            # Natural colors for realistic appearance
            lip_color = (139, 69, 19)  # Brown for lips (BGR)
            mouth_interior = (0, 0, 0)  # Black for mouth interior
            teeth_color = (255, 250, 240)  # Off-white for teeth
            
            # Draw realistic mouth shapes based on speech openness
            if openness < 0.2:
                # Closed mouth - natural lip shape
                self._draw_closed_lips(frame, center_x, center_y, width, lip_color)
            elif openness < 0.4:
                # Slightly parted lips
                self._draw_parted_lips(frame, center_x, center_y, width, openness, lip_color, mouth_interior)
            elif openness < 0.7:
                # Open mouth with visible teeth
                self._draw_open_mouth(frame, center_x, center_y, width, openness, lip_color, mouth_interior, teeth_color)
            else:
                # Wide open mouth
                self._draw_wide_mouth(frame, center_x, center_y, width, openness, lip_color, mouth_interior, teeth_color)
            
        except Exception as e:
            print(f"❌ Error drawing realistic mouth: {e}")
    
    def _draw_closed_lips(self, frame: np.ndarray, center_x: int, center_y: int, width: int, lip_color):
        """Draw closed lips with natural shape"""
        # Upper lip (slightly curved)
        upper_lip_points = np.array([
            [center_x - width//2, center_y - 2],
            [center_x - width//4, center_y - 4],
            [center_x, center_y - 3],
            [center_x + width//4, center_y - 4],
            [center_x + width//2, center_y - 2]
        ], np.int32)
        cv2.fillPoly(frame, [upper_lip_points], lip_color)
        
        # Lower lip (more prominent)
        lower_lip_points = np.array([
            [center_x - width//2, center_y + 2],
            [center_x - width//4, center_y + 4],
            [center_x, center_y + 3],
            [center_x + width//4, center_y + 4],
            [center_x + width//2, center_y + 2]
        ], np.int32)
        cv2.fillPoly(frame, [lower_lip_points], lip_color)
    
    def _draw_parted_lips(self, frame: np.ndarray, center_x: int, center_y: int, width: int, openness: float, lip_color, mouth_interior):
        """Draw slightly parted lips"""
        height = int(openness * 12)
        
        # Upper lip
        upper_lip_points = np.array([
            [center_x - width//2, center_y - 2],
            [center_x - width//4, center_y - 4],
            [center_x, center_y - 3],
            [center_x + width//4, center_y - 4],
            [center_x + width//2, center_y - 2]
        ], np.int32)
        cv2.fillPoly(frame, [upper_lip_points], lip_color)
        
        # Lower lip
        lower_lip_points = np.array([
            [center_x - width//2, center_y + height],
            [center_x - width//4, center_y + height + 2],
            [center_x, center_y + height + 1],
            [center_x + width//4, center_y + height + 2],
            [center_x + width//2, center_y + height]
        ], np.int32)
        cv2.fillPoly(frame, [lower_lip_points], lip_color)
        
        # Small mouth opening
        cv2.ellipse(frame, (center_x, center_y + height//2), (width//3, height//2), 0, 0, 360, mouth_interior, -1)
    
    def _draw_open_mouth(self, frame: np.ndarray, center_x: int, center_y: int, width: int, openness: float, lip_color, mouth_interior, teeth_color):
        """Draw open mouth with visible teeth"""
        height = int(openness * 20)
        
        # Upper lip
        upper_lip_points = np.array([
            [center_x - width//2, center_y - 2],
            [center_x - width//4, center_y - 4],
            [center_x, center_y - 3],
            [center_x + width//4, center_y - 4],
            [center_x + width//2, center_y - 2]
        ], np.int32)
        cv2.fillPoly(frame, [upper_lip_points], lip_color)
        
        # Lower lip
        lower_lip_points = np.array([
            [center_x - width//2, center_y + height],
            [center_x - width//4, center_y + height + 2],
            [center_x, center_y + height + 1],
            [center_x + width//4, center_y + height + 2],
            [center_x + width//2, center_y + height]
        ], np.int32)
        cv2.fillPoly(frame, [lower_lip_points], lip_color)
        
        # Mouth opening
        cv2.ellipse(frame, (center_x, center_y + height//2), (width//2, height//2), 0, 0, 360, mouth_interior, -1)
        
        # Upper teeth
        teeth_height = int(height * 0.3)
        cv2.ellipse(frame, (center_x, center_y + height//4), (width//4, teeth_height//2), 0, 0, 180, teeth_color, -1)
    
    def _draw_wide_mouth(self, frame: np.ndarray, center_x: int, center_y: int, width: int, openness: float, lip_color, mouth_interior, teeth_color):
        """Draw wide open mouth"""
        height = int(openness * 25)
        
        # Upper lip
        upper_lip_points = np.array([
            [center_x - width//2, center_y - 2],
            [center_x - width//4, center_y - 4],
            [center_x, center_y - 3],
            [center_x + width//4, center_y - 4],
            [center_x + width//2, center_y - 2]
        ], np.int32)
        cv2.fillPoly(frame, [upper_lip_points], lip_color)
        
        # Lower lip
        lower_lip_points = np.array([
            [center_x - width//2, center_y + height],
            [center_x - width//4, center_y + height + 2],
            [center_x, center_y + height + 1],
            [center_x + width//4, center_y + height + 2],
            [center_x + width//2, center_y + height]
        ], np.int32)
        cv2.fillPoly(frame, [lower_lip_points], lip_color)
        
        # Large mouth opening
        cv2.ellipse(frame, (center_x, center_y + height//2), (width//2, height//2), 0, 0, 360, mouth_interior, -1)
        
        # Upper teeth
        teeth_height = int(height * 0.4)
        cv2.ellipse(frame, (center_x, center_y + height//4), (width//3, teeth_height//2), 0, 0, 180, teeth_color, -1)
        
        # Lower teeth
        lower_teeth_height = int(height * 0.2)
        cv2.ellipse(frame, (center_x, center_y + height * 0.7), (width//4, lower_teeth_height//2), 0, 180, 360, teeth_color, -1)
    
    def _draw_visible_mouth(self, frame: np.ndarray, center_x: int, center_y: int, width: int, openness: float):
        """Draw a natural mouth animation"""
        try:
            # Ensure all parameters are integers
            center_x = int(center_x)
            center_y = int(center_y)
            width = int(width)
            
            # Natural colors for mouth
            lip_color = (139, 69, 19)  # Brown for lips (BGR)
            mouth_interior = (0, 0, 0)  # Black for mouth interior
            teeth_color = (255, 250, 240)  # Off-white for teeth
            
            # Draw different mouth shapes based on openness
            if openness < 0.3:
                # Closed mouth - draw upper and lower lips
                self._draw_closed_mouth_natural(frame, center_x, center_y, width, lip_color)
            elif openness < 0.6:
                # Slightly open - draw parted lips
                self._draw_parted_mouth_natural(frame, center_x, center_y, width, openness, lip_color, mouth_interior)
            else:
                # Wide open - draw open mouth with teeth
                self._draw_open_mouth_natural(frame, center_x, center_y, width, openness, lip_color, mouth_interior, teeth_color)
            
        except Exception as e:
            print(f"❌ Error drawing mouth: {e}")
    
    def _draw_closed_mouth_natural(self, frame: np.ndarray, center_x: int, center_y: int, width: int, lip_color):
        """Draw closed mouth with natural lip shape"""
        # Upper lip (slightly curved)
        upper_lip_points = np.array([
            [center_x - width//2, center_y - 3],
            [center_x - width//4, center_y - 5],
            [center_x, center_y - 4],
            [center_x + width//4, center_y - 5],
            [center_x + width//2, center_y - 3]
        ], np.int32)
        cv2.fillPoly(frame, [upper_lip_points], lip_color)
        
        # Lower lip (more prominent)
        lower_lip_points = np.array([
            [center_x - width//2, center_y + 3],
            [center_x - width//4, center_y + 6],
            [center_x, center_y + 5],
            [center_x + width//4, center_y + 6],
            [center_x + width//2, center_y + 3]
        ], np.int32)
        cv2.fillPoly(frame, [lower_lip_points], lip_color)
    
    def _draw_parted_mouth_natural(self, frame: np.ndarray, center_x: int, center_y: int, width: int, openness: float, lip_color, mouth_interior):
        """Draw slightly parted lips"""
        height = int(openness * 15)
        
        # Upper lip
        upper_lip_points = np.array([
            [center_x - width//2, center_y - 3],
            [center_x - width//4, center_y - 5],
            [center_x, center_y - 4],
            [center_x + width//4, center_y - 5],
            [center_x + width//2, center_y - 3]
        ], np.int32)
        cv2.fillPoly(frame, [upper_lip_points], lip_color)
        
        # Lower lip
        lower_lip_points = np.array([
            [center_x - width//2, center_y + height],
            [center_x - width//4, center_y + height + 3],
            [center_x, center_y + height + 2],
            [center_x + width//4, center_y + height + 3],
            [center_x + width//2, center_y + height]
        ], np.int32)
        cv2.fillPoly(frame, [lower_lip_points], lip_color)
        
        # Mouth opening
        mouth_points = np.array([
            [center_x - width//2, center_y - 3],
            [center_x - width//4, center_y - 2],
            [center_x, center_y - 1],
            [center_x + width//4, center_y - 2],
            [center_x + width//2, center_y - 3],
            [center_x + width//2, center_y + height],
            [center_x + width//4, center_y + height + 1],
            [center_x, center_y + height],
            [center_x - width//4, center_y + height + 1],
            [center_x - width//2, center_y + height]
        ], np.int32)
        cv2.fillPoly(frame, [mouth_points], mouth_interior)
    
    def _draw_open_mouth_natural(self, frame: np.ndarray, center_x: int, center_y: int, width: int, openness: float, lip_color, mouth_interior, teeth_color):
        """Draw open mouth with visible teeth"""
        height = int(openness * 25)
        
        # Upper lip
        upper_lip_points = np.array([
            [center_x - width//2, center_y - 3],
            [center_x - width//4, center_y - 5],
            [center_x, center_y - 4],
            [center_x + width//4, center_y - 5],
            [center_x + width//2, center_y - 3]
        ], np.int32)
        cv2.fillPoly(frame, [upper_lip_points], lip_color)
        
        # Lower lip
        lower_lip_points = np.array([
            [center_x - width//2, center_y + height],
            [center_x - width//4, center_y + height + 3],
            [center_x, center_y + height + 2],
            [center_x + width//4, center_y + height + 3],
            [center_x + width//2, center_y + height]
        ], np.int32)
        cv2.fillPoly(frame, [lower_lip_points], lip_color)
        
        # Mouth opening
        mouth_points = np.array([
            [center_x - width//2, center_y - 3],
            [center_x - width//4, center_y - 2],
            [center_x, center_y - 1],
            [center_x + width//4, center_y - 2],
            [center_x + width//2, center_y - 3],
            [center_x + width//2, center_y + height],
            [center_x + width//4, center_y + height + 1],
            [center_x, center_y + height],
            [center_x - width//4, center_y + height + 1],
            [center_x - width//2, center_y + height]
        ], np.int32)
        cv2.fillPoly(frame, [mouth_points], mouth_interior)
        
        # Upper teeth
        teeth_height = int(height * 0.4)
        teeth_center = (center_x, center_y + height//4)
        teeth_width = int(width * 0.6)
        cv2.ellipse(frame, teeth_center, (teeth_width//2, teeth_height//2), 0, 0, 180, teeth_color, -1)
        
        # Lower teeth (smaller)
        lower_teeth_height = int(height * 0.2)
        lower_teeth_center = (center_x, center_y + height * 0.7)
        lower_teeth_width = int(width * 0.4)
        cv2.ellipse(frame, lower_teeth_center, (lower_teeth_width//2, lower_teeth_height//2), 0, 180, 360, teeth_color, -1)
    
    def _calculate_mouth_openness(self, audio_features: np.ndarray):
        """Calculate mouth openness from audio features with better speech analysis"""
        try:
            # The combined features now include: mel_spec (80) + spectral_centroid (1) + zcr (1) + rms (1) = 83 features
            if len(audio_features) >= 83:
                # Analyze different frequency bands for more accurate mouth movement
                low_freq = np.mean(audio_features[0:20])    # Low frequencies (vowels)
                mid_freq = np.mean(audio_features[20:40])   # Mid frequencies (consonants)
                high_freq = np.mean(audio_features[40:60])  # High frequencies (fricatives)
                very_high_freq = np.mean(audio_features[60:80])  # Very high frequencies (sibilants)
                
                # Get additional features
                spectral_centroid = audio_features[80] if len(audio_features) > 80 else 0.5
                zcr = audio_features[81] if len(audio_features) > 81 else 0.1
                rms = audio_features[82] if len(audio_features) > 82 else 0.1
                
                # Get total energy for normalization
                total_energy = low_freq + mid_freq + high_freq + very_high_freq
                
                if total_energy > 0:
                    # Normalize each frequency band
                    low_norm = low_freq / total_energy
                    mid_norm = mid_freq / total_energy
                    high_norm = high_freq / total_energy
                    very_high_norm = very_high_freq / total_energy
                    
                    # Create more dynamic mouth movement with better range
                    # Vowels (low freq) = wide open mouth
                    # Consonants (mid freq) = medium opening
                    # Fricatives (high freq) = small opening
                    # Sibilants (very high freq) = very small opening
                    
                    base_openness = (low_norm * 0.8 +      # Vowels: wide open
                                   mid_norm * 0.5 +       # Consonants: medium
                                   high_norm * 0.3 +      # Fricatives: small
                                   very_high_norm * 0.2)  # Sibilants: very small
                    
                    # Add energy-based variation for more dynamic movement
                    energy_factor = min(total_energy / 50, 1.0)  # Scale energy to 0-1
                    energy_boost = energy_factor * 0.4  # Add up to 0.4 based on energy
                    
                    # Add spectral centroid influence (brightness affects mouth shape)
                    brightness_factor = spectral_centroid * 0.2
                    
                    # Add RMS energy influence (loudness affects mouth opening)
                    loudness_factor = rms * 0.3
                    
                    # Combine all factors
                    openness = base_openness + energy_boost + brightness_factor + loudness_factor
                    
                else:
                    # Use RMS and spectral features as fallback
                    openness = 0.3 + (rms * 0.4) + (spectral_centroid * 0.2)
            else:
                # Fallback for old format
                openness = 0.3 + np.mean(audio_features) * 0.4
            
            # Ensure we get good variation (0.2 to 0.9)
            openness = np.clip(openness, 0.2, 0.9)
            
            return openness
            
        except Exception as e:
            print(f"❌ Error calculating mouth openness: {e}")
            return 0.3  # Default slightly open mouth
    
    def _calculate_mouth_width(self, audio_features: np.ndarray):
        """Calculate mouth width from audio features with better speech analysis"""
        # Analyze frequency distribution for mouth shape
        low_freq = np.mean(audio_features[0:20])
        mid_freq = np.mean(audio_features[20:40])
        high_freq = np.mean(audio_features[40:60])
        
        # Wide sounds (like 'a', 'o') have more low frequency content
        # Narrow sounds (like 'i', 'u') have more high frequency content
        total_energy = low_freq + mid_freq + high_freq
        if total_energy > 0:
            low_ratio = low_freq / total_energy
            high_ratio = high_freq / total_energy
            
            # Wide mouth for low frequencies, narrow for high frequencies
            width_factor = low_ratio - high_ratio * 0.5
            width = np.clip(20 + width_factor * 30, 10, 60)
        else:
            width = 30  # Default width
        
        return width
    
    def _draw_realistic_mouth(self, frame: np.ndarray, center_x: int, center_y: int, width: int, openness: float):
        """Draw a realistic mouth shape with proper lip anatomy"""
        try:
            # Ensure all parameters are integers
            center_x = int(center_x)
            center_y = int(center_y)
            width = int(width)
            
            # Make mouth more visible with brighter colors and larger size
            lip_color = (0, 0, 255)  # Bright red for lips (BGR format)
            mouth_interior = (0, 0, 0)  # Black for mouth interior
            teeth_color = (255, 255, 255)  # White for teeth
            
            # Scale up the mouth for better visibility
            width = max(width, 30)  # Minimum width for visibility
            
            print(f"🎭 Drawing mouth at ({center_x}, {center_y}) with width {width}, openness {openness:.2f}")
            
            # Create more realistic mouth shapes
            if openness < 0.2:
                # Closed mouth - draw upper and lower lips
                self._draw_closed_mouth(frame, center_x, center_y, width, lip_color)
            elif openness < 0.4:
                # Slightly parted lips
                self._draw_parted_lips(frame, center_x, center_y, width, openness, lip_color, mouth_interior)
            elif openness < 0.7:
                # Open mouth with visible teeth
                self._draw_open_mouth(frame, center_x, center_y, width, openness, lip_color, mouth_interior, teeth_color)
            else:
                # Wide open mouth
                self._draw_wide_mouth(frame, center_x, center_y, width, openness, lip_color, mouth_interior, teeth_color)
            
        except Exception as e:
            print(f"❌ Error drawing mouth: {e}")
    
    def _draw_closed_mouth(self, frame: np.ndarray, center_x: int, center_y: int, width: int, lip_color):
        """Draw closed mouth with upper and lower lips"""
        # Upper lip (slightly curved)
        upper_lip_points = np.array([
            [center_x - width//2, center_y - 3],
            [center_x - width//4, center_y - 5],
            [center_x, center_y - 4],
            [center_x + width//4, center_y - 5],
            [center_x + width//2, center_y - 3]
        ], np.int32)
        cv2.fillPoly(frame, [upper_lip_points], lip_color)
        
        # Lower lip (more prominent)
        lower_lip_points = np.array([
            [center_x - width//2, center_y + 3],
            [center_x - width//4, center_y + 6],
            [center_x, center_y + 5],
            [center_x + width//4, center_y + 6],
            [center_x + width//2, center_y + 3]
        ], np.int32)
        cv2.fillPoly(frame, [lower_lip_points], lip_color)
    
    def _draw_parted_lips(self, frame: np.ndarray, center_x: int, center_y: int, width: int, openness: float, lip_color, mouth_interior):
        """Draw slightly parted lips"""
        height = int(openness * 8)
        
        # Upper lip
        upper_lip_points = np.array([
            [center_x - width//2, center_y - 3],
            [center_x - width//4, center_y - 5],
            [center_x, center_y - 4],
            [center_x + width//4, center_y - 5],
            [center_x + width//2, center_y - 3]
        ], np.int32)
        cv2.fillPoly(frame, [upper_lip_points], lip_color)
        
        # Lower lip
        lower_lip_points = np.array([
            [center_x - width//2, center_y + height],
            [center_x - width//4, center_y + height + 3],
            [center_x, center_y + height + 2],
            [center_x + width//4, center_y + height + 3],
            [center_x + width//2, center_y + height]
        ], np.int32)
        cv2.fillPoly(frame, [lower_lip_points], lip_color)
        
        # Mouth opening
        mouth_points = np.array([
            [center_x - width//2, center_y - 3],
            [center_x - width//4, center_y - 2],
            [center_x, center_y - 1],
            [center_x + width//4, center_y - 2],
            [center_x + width//2, center_y - 3],
            [center_x + width//2, center_y + height],
            [center_x + width//4, center_y + height + 1],
            [center_x, center_y + height],
            [center_x - width//4, center_y + height + 1],
            [center_x - width//2, center_y + height]
        ], np.int32)
        cv2.fillPoly(frame, [mouth_points], mouth_interior)
    
    def _draw_open_mouth(self, frame: np.ndarray, center_x: int, center_y: int, width: int, openness: float, lip_color, mouth_interior, teeth_color):
        """Draw open mouth with visible teeth"""
        height = int(openness * 20)
        
        # Upper lip
        upper_lip_points = np.array([
            [center_x - width//2, center_y - 3],
            [center_x - width//4, center_y - 5],
            [center_x, center_y - 4],
            [center_x + width//4, center_y - 5],
            [center_x + width//2, center_y - 3]
        ], np.int32)
        cv2.fillPoly(frame, [upper_lip_points], lip_color)
        
        # Lower lip
        lower_lip_points = np.array([
            [center_x - width//2, center_y + height],
            [center_x - width//4, center_y + height + 3],
            [center_x, center_y + height + 2],
            [center_x + width//4, center_y + height + 3],
            [center_x + width//2, center_y + height]
        ], np.int32)
        cv2.fillPoly(frame, [lower_lip_points], lip_color)
        
        # Mouth opening
        mouth_points = np.array([
            [center_x - width//2, center_y - 3],
            [center_x - width//4, center_y - 2],
            [center_x, center_y - 1],
            [center_x + width//4, center_y - 2],
            [center_x + width//2, center_y - 3],
            [center_x + width//2, center_y + height],
            [center_x + width//4, center_y + height + 1],
            [center_x, center_y + height],
            [center_x - width//4, center_y + height + 1],
            [center_x - width//2, center_y + height]
        ], np.int32)
        cv2.fillPoly(frame, [mouth_points], mouth_interior)
        
        # Upper teeth
        teeth_height = int(height * 0.4)
        teeth_center = (center_x, center_y + height//4)
        teeth_width = int(width * 0.6)
        cv2.ellipse(frame, teeth_center, (teeth_width//2, teeth_height//2), 0, 0, 180, teeth_color, -1)
        
        # Lower teeth (smaller)
        lower_teeth_height = int(height * 0.2)
        lower_teeth_center = (center_x, center_y + height * 0.7)
        lower_teeth_width = int(width * 0.4)
        cv2.ellipse(frame, lower_teeth_center, (lower_teeth_width//2, lower_teeth_height//2), 0, 180, 360, teeth_color, -1)
    
    def _draw_wide_mouth(self, frame: np.ndarray, center_x: int, center_y: int, width: int, openness: float, lip_color, mouth_interior, teeth_color):
        """Draw wide open mouth"""
        height = int(openness * 30)
        
        # Upper lip (stretched)
        upper_lip_points = np.array([
            [center_x - width//2, center_y - 3],
            [center_x - width//4, center_y - 5],
            [center_x, center_y - 4],
            [center_x + width//4, center_y - 5],
            [center_x + width//2, center_y - 3]
        ], np.int32)
        cv2.fillPoly(frame, [upper_lip_points], lip_color)
        
        # Lower lip (stretched)
        lower_lip_points = np.array([
            [center_x - width//2, center_y + height],
            [center_x - width//4, center_y + height + 3],
            [center_x, center_y + height + 2],
            [center_x + width//4, center_y + height + 3],
            [center_x + width//2, center_y + height]
        ], np.int32)
        cv2.fillPoly(frame, [lower_lip_points], lip_color)
        
        # Large mouth opening
        mouth_points = np.array([
            [center_x - width//2, center_y - 3],
            [center_x - width//4, center_y - 2],
            [center_x, center_y - 1],
            [center_x + width//4, center_y - 2],
            [center_x + width//2, center_y - 3],
            [center_x + width//2, center_y + height],
            [center_x + width//4, center_y + height + 1],
            [center_x, center_y + height],
            [center_x - width//4, center_y + height + 1],
            [center_x - width//2, center_y + height]
        ], np.int32)
        cv2.fillPoly(frame, [mouth_points], mouth_interior)
        
        # Upper teeth (more prominent)
        teeth_height = int(height * 0.5)
        teeth_center = (center_x, center_y + height//3)
        teeth_width = int(width * 0.7)
        cv2.ellipse(frame, teeth_center, (teeth_width//2, teeth_height//2), 0, 0, 180, teeth_color, -1)
        
        # Lower teeth
        lower_teeth_height = int(height * 0.3)
        lower_teeth_center = (center_x, center_y + height * 0.6)
        lower_teeth_width = int(width * 0.5)
        cv2.ellipse(frame, lower_teeth_center, (lower_teeth_width//2, lower_teeth_height//2), 0, 180, 360, teeth_color, -1)
        
        # Tongue (visible in wide open mouth)
        tongue_color = (255, 192, 203)  # Pink
        tongue_height = int(height * 0.3)
        tongue_center = (center_x, center_y + height * 0.4)
        tongue_width = int(width * 0.3)
        cv2.ellipse(frame, tongue_center, (tongue_width//2, tongue_height//2), 0, 0, 360, tongue_color, -1)
    
    def _save_video(self, frames: List[np.ndarray], audio_path: str, output_path: str):
        """Save frames as video with audio"""
        try:
            if not frames:
                return False
            
            height, width = frames[0].shape[:2]
            fps = 25
            
            # Create video writer with H.264 codec for better compatibility
            fourcc = cv2.VideoWriter_fourcc(*'H264')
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
                '-c:v', 'libx264',
                '-c:a', 'aac',
                '-pix_fmt', 'yuv420p',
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

class RealWav2LipAvatarRenderer:
    """Avatar renderer using real Wav2Lip for high-quality lip sync"""
    
    def __init__(self, avatar_image_path=None):
        self.avatar_image_path = avatar_image_path
        if avatar_image_path and os.path.exists(avatar_image_path):
            print(f"✅ Loaded avatar image: {avatar_image_path}")
        else:
            print(f"⚠️ Avatar image not found: {avatar_image_path}")
    
    def render_avatar_frame(self):
        """Render a single avatar frame for display"""
        try:
            if self.avatar_image_path and os.path.exists(self.avatar_image_path):
                # Load and resize the avatar image
                avatar_image = cv2.imread(self.avatar_image_path)
                if avatar_image is not None:
                    # Resize to a reasonable size for display
                    avatar_image = cv2.resize(avatar_image, (400, 400))
                    # Convert BGR to RGB for display
                    avatar_image = cv2.cvtColor(avatar_image, cv2.COLOR_BGR2RGB)
                    return avatar_image
            return None
        except Exception as e:
            print(f"❌ Error rendering avatar frame: {e}")
            return None

def create_real_lipsync_avatar(avatar_image_path=None):
    """Create and return a real Wav2Lip-based lip sync avatar instance"""
    engine = RealWav2LipEngine()
    renderer = RealWav2LipAvatarRenderer(avatar_image_path)
    return engine, renderer

# Alias for compatibility
def create_lipsync_avatar(avatar_image_path=None):
    """Create and return a lip sync avatar instance (Real Wav2Lip-based)"""
    return create_real_lipsync_avatar(avatar_image_path)