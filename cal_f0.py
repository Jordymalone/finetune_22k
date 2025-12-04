import os
from pitch_shifter import pitch_shifter, diff
import soundfile as sf
import librosa
import numpy as np

def main():
    path1 = "/mnt/Linux_DATA/synthesis/model/finetune/gen_audio/1/angry_1_finetune_4779.wav_happy.wav" # fine-tuned sound, with emotion
    path2 = "/mnt/Linux_DATA/synthesis/model/finetune/gen_audio/4779/angry_1_pretrain.wav" # original sound

    # calculate the difference between two sounds
    difference, mean, semitone = diff.cal_f0_diff(path1, path2)

    print(difference.shape, mean, semitone)

    data, sr = pitch_shifter.load_file(path2)

    # shift the f0 of the sound
    result = pitch_shifter.f0_processing(data, sr=16000, semitone=0.85780642291954)
    sf.write("test.wav", result, 16000, "PCM_24")

def compute_f0(audio_path):
    # 讀取音訊文件並提取基頻（f0）
    y, sr = librosa.load(audio_path)
    f0, voiced_flag, voiced_probs = librosa.pyin(y, fmin=50, fmax=400, sr=sr)
    removed_nan = remove_nan_values(f0)
    f0 = np.mean(removed_nan)
    return f0

def calculate_f0_difference(f0_speaker1, f0_speaker2):
    # 計算兩個語者之間的f0差異
    f0_difference = np.abs(f0_speaker1 - f0_speaker2)
    return f0_difference

def remove_nan_values(arr):
    # 找到 NaN 值的索引
    nan_indices = np.isnan(arr)
    # 使用布林索引刪除 NaN 值
    arr_without_nan = arr[~nan_indices]
    return arr_without_nan


if __name__ == "__main__":
    # main()

    # 計算兩個語者的f0序列
    path1 = "/mnt/Linux_DATA/synthesis/model/finetune/gen_audio/1/angry_1_finetune_4779.wav_happy.wav" # fine-tuned sound, with emotion
    path2 = "/mnt/Linux_DATA/synthesis/model/finetune/gen_audio/4779/angry_1_pretrain.wav" # original sound

    f0_speaker1 = compute_f0(path1)
    f0_speaker2 = compute_f0(path2)

    print(f0_speaker1, f0_speaker2)
    print(f0_speaker1 - f0_speaker2)

    print(f0_speaker2 / f0_speaker1)

    # # 印出f0差異的統計信息
    # print("Mean f0 difference:", np.mean(f0_difference))
    # print("Standard deviation of f0 difference:", np.std(f0_difference))

    main()
