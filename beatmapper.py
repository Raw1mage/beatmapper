import librosa
import pandas as pd
import numpy as np

def generate_beat_table(audio_path, output_csv):
    print(f"正在分析 {audio_path}...")
    
    # 1. 載入音訊
    y, sr = librosa.load(audio_path)
    
    # 2. 抓取節拍 (Beat Tracking)
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    
    # 3. 轉成秒數
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)
    
    # 4. 存成 CSV
    df = pd.DataFrame({
        'beat_index': range(len(beat_times)),
        'timestamp': np.round(beat_times, 3) # 小數點後三位
    })
    
    df.to_csv(output_csv, index=False)
    print(f"完成！已輸出至 {output_csv}")
    print(f"偵測到的平均 BPM: {tempo:.2f}")

# 使用
generate_beat_table('你的音樂.mp3', 'beat_map.csv')