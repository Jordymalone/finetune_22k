import pyworld as pw
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
import soundfile as sf
import os
from typing import Tuple


def load_file(path: str) -> Tuple[np.ndarray , int]:
    sr = librosa.get_samplerate(path)
    try:
        data, sr = librosa.load(path=path, sr=sr)
    except Exception as e:
        print(e)

    data = data.astype(np.float) # world use float type    
    return data, sr

def f0_processing(data: np.ndarray, sr: int, semitone: float)-> None:
    if semitone <=0:
        print("Semi tone must be a number between 0~2")
        return

    f0, t0 = pw.harvest(data, sr)              # harvest: find most likly F0 frequency
    f0 = pw.stonemask(data, f0, t0, sr)        # stonemask: modify the output comes from harvest
    sp_f0 = pw.cheaptrick(data, f0, t0, sr)    # cheaptrick: get spectral envelope stonemask output(which is F0)
    ap_h0 = pw.d4c(data, f0, t0, sr)           # d4c: same as cheaptrick, but cheaptrick considers harmonic and noise, and d4c do not
    f0*=semitone                               # tuning f0 with semitone

    y_h = pw.synthesize(f0, sp_f0, ap_h0, sr, pw.default_frame_period)

    return y_h


def cal_f0(data: np.ndarray, sr: int) -> None:
    f0, t0 = pw.harvest(data, sr)
    f0 = pw.stonemask(data, f0, t0, sr)
    f0 = np.nonzero(f0)   
    f0 = abs(np.mean(f0))
    return f0

def loudness_change(data: np.ndarray, sr: int, loudness: float) -> None:
    if loudness <=0:
        print("Loudness must be a number which >0")
        return
    
    data*=loudness
    data = librosa.resample(data, orig_sr=sr, target_sr=sr)

    return data

def duration_change(data: np.ndarray, sr: int, rate: float) -> None:
    data = librosa.effects.time_stretch(data, rate=rate)
    return data

def pitch_change(data: np.ndarray, sr: int, semitone: float) -> None:
    data = librosa.effects.pitch_shift(y=data, sr=sr, n_steps=semitone, bins_per_octave=12)
    return data

def plot_f0_librosa(data: np.ndarray, sr: int, plot: str) -> None:
    print(data.shape)

    f0, _, _ = librosa.pyin(data,
                            fmin=librosa.note_to_hz('C2'),
                            fmax=librosa.note_to_hz('C7')
                        )
    
    times = librosa.times_like(f0)

    D = librosa.amplitude_to_db(np.abs(librosa.stft(data)), ref=np.max)
    fig, ax = plt.subplots()
    img = librosa.display.specshow(D, x_axis='time', y_axis='log', ax=ax)
    ax.set(title='pYIN fundamental frequency estimation')
    fig.colorbar(img, ax=ax, format="%+2.f dB")
    ax.plot(times, f0, label='f0', color='cyan', linewidth=3)
    ax.legend(loc='upper right')
    plt.savefig(f'{plot}.png')


def plot_waveform(data: np.ndarray, sr: int) -> None:
    librosa.display.waveshow(y=data, sr=sr)
    plt.show()
    
def plot_spectrogram(data: np.ndarray, sr: int) -> None:
    D = librosa.stft(data) # short time ft, STFT
    S_db = librosa.amplitude_to_db(np.abs(D),ref=np.max)

    plt.figure()
    librosa.display.specshow(S_db)
    plt.colorbar()
    plt.show()
 