#!/usr/bin/env python3
"""
Extract frames from the generated lip-sync video to verify mouth animation
"""

import cv2
import os
import sys

def extract_frames_from_video(video_path, output_dir="extracted_frames"):
    """Extract frames from video and save as images"""
    
    if not os.path.exists(video_path):
        print(f"❌ Video file not found: {video_path}")
        return
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"❌ Could not open video: {video_path}")
        return
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps
    
    print(f"📹 Video Info:")
    print(f"   File: {video_path}")
    print(f"   FPS: {fps}")
    print(f"   Frames: {frame_count}")
    print(f"   Duration: {duration:.2f}s")
    print(f"   Output: {output_dir}")
    
    frame_idx = 0
    extracted_count = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        # Save every 5th frame to avoid too many files
        if frame_idx % 5 == 0:
            frame_filename = f"frame_{frame_idx:04d}.jpg"
            frame_path = os.path.join(output_dir, frame_filename)
            cv2.imwrite(frame_path, frame)
            extracted_count += 1
            
            if extracted_count <= 10:  # Show first 10 frames
                print(f"✅ Extracted frame {frame_idx}: {frame_filename}")
        
        frame_idx += 1
    
    cap.release()
    
    print(f"\n🎉 Extraction complete!")
    print(f"   Total frames in video: {frame_count}")
    print(f"   Frames extracted: {extracted_count}")
    print(f"   Output directory: {output_dir}")
    
    # List the extracted files
    if os.path.exists(output_dir):
        files = [f for f in os.listdir(output_dir) if f.endswith('.jpg')]
        files.sort()
        print(f"\n📁 Extracted files:")
        for file in files[:10]:  # Show first 10 files
            print(f"   {file}")
        if len(files) > 10:
            print(f"   ... and {len(files) - 10} more files")

def main():
    # Find the most recent lip-sync video
    video_files = [f for f in os.listdir('.') if f.startswith('lipsync_output_') and f.endswith('.mp4')]
    
    if not video_files:
        print("❌ No lip-sync video files found")
        print("   Looking for files like: lipsync_output_YYYYMMDD_HHMMSS.mp4")
        return
    
    # Get the most recent video
    video_files.sort(reverse=True)
    latest_video = video_files[0]
    
    print(f"🎬 Found video: {latest_video}")
    
    # Extract frames
    extract_frames_from_video(latest_video)

if __name__ == "__main__":
    main()