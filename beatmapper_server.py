
import os
import librosa
import pandas as pd
import numpy as np
from flask import Flask, request, render_template, send_file, jsonify
from werkzeug.utils import secure_filename

import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB limit

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

def analyze_beat(audio_path):
    logger.info(f"Starting beat analysis for: {audio_path}")
    
    # 1. Load Audio
    # Use duration=None to load full audio, or limit it if it's too slow.
    # For a "small web server", loading full audio is fine for reasonable lengths.
    y, sr = librosa.load(audio_path)
    logger.info(f"Audio loaded. Sample rate: {sr}, Duration: {librosa.get_duration(y=y, sr=sr):.2f}s")
    
    # 2. Beat Tracking
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    if isinstance(tempo, np.ndarray):
        tempo = tempo.item()
    logger.info(f"Beat tracking completed. Estimated BPM: {tempo:.2f}, Detected beats: {len(beat_frames)}")
    
    # --- New Feature: Smart Adaptive Downbeat Detection ---
    
    # 1. Compute spectral features
    # Use low-frequency onset strength for Downbeat (Kick) detection to distinguish from Snare (Beat 2/4)
    # Standard onset for general energy
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    
    # Low-freq onset (Approx < 250Hz for Kick)
    S = librosa.feature.melspectrogram(y=y, sr=sr, fmax=250)
    onset_env_low = librosa.onset.onset_strength(S=librosa.power_to_db(S, ref=np.max))
    
    # Normalize envelopes
    if onset_env.max() > 0: onset_env /= onset_env.max()
    if onset_env_low.max() > 0: onset_env_low /= onset_env_low.max()
    
    # 2. Get data at beat locations
    max_frame = min(len(onset_env), len(onset_env_low)) - 1
    valid_beat_frames = np.clip(beat_frames, 0, max_frame)
    
    beat_energies = onset_env[valid_beat_frames]
    beat_energies_low = onset_env_low[valid_beat_frames]
    
    # 3. Adaptive Windowed Downbeat Tracking
    # Instead of one global offset, re-evaluate every ~4 measures (16 beats)
    window_size = 16 
    beats_per_measure = 4
    is_downbeat = [False] * len(beat_frames)
    
    for start_idx in range(0, len(beat_frames), window_size):
        end_idx = min(start_idx + window_size, len(beat_frames))
        chunk_low_energies = beat_energies_low[start_idx:end_idx]
        
        # If chunk is too short, just carry over previous logic or default to 0
        if len(chunk_low_energies) < 4:
            # Fallback: keep pattern from best_offset of previous block if possible, else 0
            best_offset = 0 # Simplified
        else:
            # Find best local offset (0, 1, 2, 3) for this chunk
            best_offset = 0
            max_local_energy = -1
            
            for i in range(beats_per_measure):
                # Calculate energy of this phase (every 4th beat)
                # We use the LOW frequency energy to target the Kick
                current_energy = np.sum(chunk_low_energies[i::beats_per_measure])
                if current_energy > max_local_energy:
                    max_local_energy = current_energy
                    best_offset = i
        
        # Mark downbeats in this chunk
        for i in range(len(chunk_low_energies)):
            global_idx = start_idx + i
            if (i - best_offset) % beats_per_measure == 0:
                is_downbeat[global_idx] = True
                
    # -------------------------------------------------------------
    
    # 3. Convert to time
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)
    
    # 4. Create DataFrame
    # Filter out "Ghost Beats" in silence? 
    # Or just mark them with low energy. Let's add an 'energy' column.
    # User complained about "hard grabbing" in sections with NO BEAT.
    # We can use a threshold.
    
    df = pd.DataFrame({
        'beat_index': range(len(beat_times)),
        'timestamp': np.round(beat_times, 3),
        'is_downbeat': is_downbeat,
        'energy': np.round(beat_energies, 3)
    })
    
    # 5. Generate waveform data for visualization
    # Goal: ~50 points per second to keep JSON size manageable but visual enough
    fps = 50
    hop_length = int(sr / fps)
    
    # Truncate to integer number of frames for fast reshaping
    n_frames = len(y) // hop_length
    y_crop = y[:n_frames * hop_length]
    
    # Reshape and take max absolute value in each window (peak amplitude)
    y_reshaped = y_crop.reshape(n_frames, hop_length)
    # Using max ensures we see the percussion peaks clearly
    waveform = np.max(np.abs(y_reshaped), axis=1).tolist()
    
    duration = librosa.get_duration(y=y, sr=sr)
    
    return df, tempo, waveform, duration

@app.route('/')
def index():
    logger.info("Index page accessed")
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'file' not in request.files:
        logger.error("No file part in request")
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        logger.error("No selected file")
        return jsonify({'error': 'No selected file'}), 400
    
    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        logger.info(f"Receiving file: {filename}")
        file.save(filepath)
        
        try:
            df, tempo, waveform, duration = analyze_beat(filepath)
            
            # Save CSV for download (Legacy server-side save, though frontend will now generate dynamic CSV)
            csv_filename = f"{os.path.splitext(filename)[0]}_beats.csv"
            csv_path = os.path.join(app.config['UPLOAD_FOLDER'], csv_filename)
            df.to_csv(csv_path, index=False)
            logger.info(f"Analysis saved to {csv_path}")
            
            # Return JSON for frontend display
            result = {
                'tempo': float(tempo),
                'beats': df.to_dict(orient='records'),
                'waveform': waveform,
                'duration': duration,
                'csv_url': f"/download/{csv_filename}",
                'audio_url': f"/audio/{filename}"
            }
            
            # Optional: Clean up uploaded file? 
            # For now keep it simple and keep files.
            
            return jsonify(result)
            
        except Exception as e:
            logger.error(f"Analysis failed: {str(e)}", exc_info=True)
            return jsonify({'error': str(e)}), 500

@app.route('/download/<filename>')
def download_file(filename):
    return send_file(os.path.join(app.config['UPLOAD_FOLDER'], filename), as_attachment=True)

@app.route('/audio/<filename>')
def stream_audio(filename):
    return send_file(os.path.join(app.config['UPLOAD_FOLDER'], filename))

if __name__ == '__main__':
    app.run(debug=True, port=1226)
