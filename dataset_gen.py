from phoneme_process import *
import os
import argparse

import librosa
import numpy as np
import soundfile as sf

def args_parser() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--i", type=str, default=None, help="Input file path")
    parser.add_argument("--l", type=str, default=None, help="Language of the dataset")
    args = parser.parse_args()

    if args.input is None:
        if not os.path.exists(args.input):
            raise FileNotFoundError("Input file not found")
        raise ValueError("Please provide input file path")
    return args


def dataset_gen(input_path: os.path) -> bool:
    for root, dirs, files in os.walk(input_path):
        for file in files:
            if file.endswith(".wav"):
                file_path = os.path.join(root, file)
                if not os.path.exists(file_path):
                    print(f"File {file_path} not found, skipping")
                    continue

                y, sr = librosa.load(file_path)
                if sr != 22050:
                    y = librosa.resample(y, sr, 22050)
                    sf.write(file_path, y, 22050)
                    print(f'Resampled {file_path} to 22050Hz')
                


                


if __name__ == "__main__":
    args = args_parser()
    dataset_gen(args.input)