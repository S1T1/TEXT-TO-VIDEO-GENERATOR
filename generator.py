# ===============================================================================
# PREREQUISITES AND IMPORTS
# NOTE: The installation commands from the report are listed here for completeness.
# You will need to run these in your environment (e.g., Google Colab or terminal)
# before running the script.

# pip install flask-ngrok Flask gTTS
# apt-get update
# apt-get install imagemagick -y
# pip install torch diffusers transformers gtts moviepy pillow
# pip install pydub ffmpeg-python
# apt-get install ffmpeg

import re
import json
import os
import cv2
import numpy as np
from google import genai
from google.genai import types
from PIL import Image
from io import BytesIO
from gtts import gTTS
from moviepy.editor import (
    concatenate_videoclips, VideoFileClip, CompositeVideoClip,
    ImageClip, AudioFileClip, TextClip
)
from moviepy.video.fx.all import fadein, fadeout
import time

# NOTE: Replace "YOUR_API_KEY" with your actual Gemini API Key
# The key used in the report is truncated and should not be used.
# client = genai.Client(api_key="AIzaSyD55dAS4LdPut0EHM2f1U2-S1bxa7IZm-o") 
client = genai.Client(api_key="YOUR_API_KEY") 
# ===============================================================================


# ===============================================================================
# SCRIPT GENERATOR FUNCTIONS
# ===============================================================================

def generate_script_from_prompt():
    """Gathers user input and generates a structured script using the Gemini API."""
    genre = input("Enter genre for Video (e.g., 'advertisement' or 'story'): ")
    language = input("Enter language for Video (e.g., 'English'): ")
    script_disc = input("Enter small script description for Video: ")

    # The detailed prompt from the report is used to ensure structured output
    prompt = (
        f"Write a structured script of max 1000 words, ensuring each line is small of max 10 words "
        f"and serves as both a natural narration and a description of a visually engaging scene. "
        f"The script must be in {language} and fit seamlessly into a {genre} story theme. "
        f"The first line must dynamically introduce the topic while incorporating the given description: {script_disc} setting a compelling tone. "
        f"Each line of the script must: 1. Be a natural spoken narration, suitable for an advertisement or story, depending on the genre. "
        f"Avoid robotic, overly descriptive, or unnatural phrasing. 2. Describe a corresponding visual scene that aligns with the script's tone, "
        f"maintaining a consistent style across all images. 3. Be sequentially structured, ensuring each visual and audio element flows smoothly into the next. "
        f"4. Provide each script line and its corresponding image description in a simple, clear format: Use only the keys script_line and image_description for each entry. "
        f"Each entry should consist of a narration line followed by a visual description in one simple sentence. "
        f"5. For advertisements, ensure the script highlights the product's key benefits in a persuasive yet natural tone. "
        f"6. For story-based genres, maintain a strong narrative arc that builds engagement. "
        f"7. The final line should leave a lasting impression, either as a call to action or a compelling conclusion. "
        f"8. The format should look like this, and the style must remain consistent, avoiding any other form of scriptwriting or formatting: "
        f"script_line: Your script line here \n image_description: Corresponding image description here "
        f"Sample Output Structure (in proper JSON format): [ {{ 'script_line': 'Tired of ordinary soaps that leave your skin feeling dry and lifeless? Meet Ninja Sabun, the exception.', 'image_description': 'Close-up shot of a hand holding a bar of Ninja Sabun, with a subtle glow emanating from it.' }}, ... ]"
    )

    print("\nGenerating script using Gemini...")
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt
    )
    generated_script = response.text
    print("\n--- Raw Generated Script ---")
    print(generated_script)
    print("--------------------------\n")
    return generated_script

def parse_generated_script(generated_script):
    """Parses the generated text script into a list of dictionaries."""
    # Clean up the input to remove any unwanted characters or markers like 'json' or backticks
    cleaned_script = re.sub(r'```json|```|json', '', generated_script).strip()
    
    script_objects = []
    
    try:
        # Try to parse it directly as JSON if it's already in the correct format
        script_objects = json.loads(cleaned_script)
    except json.JSONDecodeError:
        # If direct JSON parsing fails, try to use regex (as per the report's code)
        # Regex for capturing lines that match the key: value structure
        # Adjusted regex to handle a single line for simplicity and robustness
        text_pattern = re.compile(r"script_line:\s*([^\n\r]*)\s*image_description:\s*([^\n\r]*)", re.DOTALL | re.IGNORECASE)
        matches = text_pattern.findall(generated_script)
        
        # Fallback to the pattern specified in the report's code (even though it looks like it's designed for JSON strings)
        if not matches:
             # Case 1: JSON format with double quotes
            json_pattern = r'"script_line":\s*"([^"]+) "\s*, \s*"image_description":\s*"([^"]+)""'
            matches = re.findall(json_pattern, cleaned_script)
        
        if matches:
            script_objects = [{"script_line": script.strip(), "image_description": image.strip()} for script, image in matches]

    if not script_objects:
        raise ValueError("Failed to parse script. The Gemini output could not be converted into a structured list of lines and descriptions.")
        
    json_output = json.dumps(script_objects, indent=4)
    print("--- Parsed Script (JSON) ---")
    print(json_output)
    print("----------------------------\n")
    return script_objects


# ===============================================================================
# VIDEO GENERATOR FUNCTIONS
# ===============================================================================

def generate_image(prompt, index, retries=3):
    """Generates an image using the Gemini API based on a prompt."""
    print(f"Generating image {index} with Gemini...")
    full_prompt = f"Generate a high-quality, visually consistent image for a video advertisement. Scene: {prompt}"
    
    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model="gemini-2.0-flash-exp-image-generation", # Model specified in the report
                contents=full_prompt,
                config=types.GenerateContentConfig(response_modalities=['Image'])
            )
            
            if not response.candidates or not response.candidates[0].content:
                print(f"Warning: No image generated for prompt {index}. Retrying...")
                time.sleep(5) # Wait before retrying
                continue
                
            for part in response.candidates[0].content.parts:
                if part.inline_data is not None:
                    image = Image.open(BytesIO(part.inline_data.data))
                    image_path = f"images/image{index}.png"
                    image.save(image_path)
                    print(f"✅ Image saved at {image_path}")
                    return image_path
            
            print(f"Unexpected format for image {index}, retrying...")
            
        except Exception as e:
            if "RESOURCE EXHAUSTED" in str(e):
                print("⚠️ API quota exceeded. Waiting before retrying...")
                time.sleep(50) 
            else:
                print(f"❌ Error generating image {index}: {e}")
                time.sleep(5)
                
    print(f"Skipping image {index} after {retries} failed attempts.")
    return None

def add_subtitle_to_image(image_path, subtitle_text, index):
    """Adds a subtitle (script line) to the generated image using OpenCV."""
    img = cv2.imread(image_path)
    if img is None:
        return image_path # Cannot read image, return original path
        
    height, width, _ = img.shape

    # Define font settings (as per report)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = min(width, height) / 800
    font_color = (255, 255, 255) # White text
    thickness = 2
    bg_color = (0, 0, 0) # Black background

    # Get text size
    (text_width, text_height), baseline = cv2.getTextSize(subtitle_text, font, font_scale, thickness)
    
    # Calculate position (bottom center)
    text_x = (width - text_width) // 2
    text_y = height - 30 # Place near the bottom

    # Draw background rectangle
    padding = 10
    cv2.rectangle(img, 
                  (text_x - padding, text_y - text_height - padding), 
                  (text_x + text_width + padding, text_y + baseline + padding), 
                  bg_color, -1)

    # Put text over the rectangle
    cv2.putText(img, subtitle_text, (text_x, text_y), font, font_scale, font_color, thickness, cv2.LINE_AA)

    # Save new image
    modified_image_path = f"images/image_with_subtitle{index}.png"
    cv2.imwrite(modified_image_path, img)
    return modified_image_path

def generate_video_clip(script_line, modified_image_path, index):
    """Generates a voiceover and combines the image and audio into a video clip."""
    
    # 1. Generate voiceover (using gTTS as per the report)
    try:
        tts = gTTS(text=script_line, lang='en', slow=False) # 'en' is hardcoded as per report example
        audio_path = f"audio/voiceover{index}.mp3"
        tts.save(audio_path)
        print(f"Voiceover saved at {audio_path}")
    except Exception as e:
        print(f"❌ Error generating voiceover for line {index}: {e}")
        return None
        
    # 2. Load the audio file to get duration
    try:
        audio_clip = AudioFileClip(audio_path)
        audio_duration = audio_clip.duration
    except Exception as e:
        print(f"❌ Error loading audio file for line {index}: {e}")
        return None

    # 3. Create video from image with subtitles + audio (using MoviePy)
    try:
        image_clip = ImageClip(modified_image_path).set_duration(audio_duration)
        video_clip = image_clip.set_audio(audio_clip)
        
        # The report's code included a line that seems like a redundant composition, 
        # so we'll use the simpler, effective video_clip object:
        # video_clip = CompositeVideoClip([video_clip]) 
        
        # 4. Save individual video
        video_output_path = f"videos/video{index}.mp4"
        video_clip.write_videofile(video_output_path, fps=24, logger=None) # logger=None to suppress MoviePy logs
        print(f"Video saved at {video_output_path}")
        
        return video_clip
    except Exception as e:
        print(f"❌ Error compiling video clip for line {index}: {e}")
        return None
    

# ===============================================================================
# MAIN EXECUTION
# ===============================================================================
def run_text_to_video_generator():
    """Main function to run the entire video generation pipeline."""
    
    # Step 0: Setup Directories
    os.makedirs("audio", exist_ok=True)
    os.makedirs("images", exist_ok=True)
    os.makedirs("videos", exist_ok=True)

    # Step 1: Generate and Parse Script
    try:
        generated_script = generate_script_from_prompt()
        script_data = parse_generated_script(generated_script)
    except Exception as e:
        print(f"\nFATAL ERROR in Script Generation/Parsing: {e}")
        return

    # Step 2: Process Each Script Line
    video_clips = []
    for i, entry in enumerate(script_data, start=1):
        script_line = entry.get("script_line")
        image_desc = entry.get("image_description")
        
        if not script_line or not image_desc:
            print(f"Skipping entry {i}: Missing script line or image description.")
            continue
            
        print(f"\n--- Processing script line {i}: '{script_line}' ---")

        # a. Generate image
        image_path = generate_image(image_desc, i)
        if image_path is None:
            # The report's flowchart suggests 'Retry or Skip Line' if image fails.
            print(f"⚠️ Skipping video for script line {i} due to missing image.")
            continue 

        # b. Add subtitle to image
        modified_image_path = add_subtitle_to_image(image_path, script_line, i)

        # c. Generate and Compile video clip
        video_clip = generate_video_clip(script_line, modified_image_path, i)
        
        if video_clip:
            video_clips.append(video_clip)


    # Step 3: Concatenate Final Video
    if video_clips:
        print("\nCombining all video clips into a final video with transitions...")
        # Apply fade-in/fade-out transitions as per the report's intention
        # Note: The original report's loop for fade-in/out seems flawed. Using a simpler fade method.
        final_clips = []
        for idx, clip in enumerate(video_clips):
            if idx > 0:
                # Add a 0.5s fade-in to every clip after the first
                clip = fadein(clip, 0.5) 
            if idx < len(video_clips) - 1:
                # Add a 0.5s fade-out to every clip except the last
                clip = fadeout(clip, 0.5) 
            final_clips.append(clip)
            
        # Concatenate clips 
        final_video = concatenate_videoclips(final_clips, method="compose")
        final_video.write_videofile("final_video.mp4", fps=24, logger=None)
        print("🎉 Final video 'final_video.mp4' created successfully!")
    else:
        print("\nNo valid video clips were generated. Final video creation skipped.")

    # Step 4: Cleanup temporary files (as per the report)
    print("\nCleaning up temporary files...")
    for folder in ["audio", "images", "videos"]:
        try:
            for file in os.listdir(folder):
                os.remove(os.path.join(folder, file))
            os.rmdir(folder)
            print(f"Cleaned up directory: {folder}")
        except Exception as e:
            print(f"Could not fully clean up {folder}: {e}")

if __name__ == "__main__":
    run_text_to_video_generator()
