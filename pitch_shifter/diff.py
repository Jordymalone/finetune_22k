from .pitch_shifter import *
import numpy as np


def padding(data: np.ndarray, data2: np.ndarray) -> list:
    if len(data) > len(data2):
        data2 = np.pad(data2, (0, len(data) - len(data2)))
    else:
        data = np.pad(data, (0, len(data2) - len(data)))
    return [data, data2]


def find_valid_range(data1, data2):
    # this function is to find the valid range of the two data, which is the range of the shorter one
    valid_range = slice(0, min(len(data1), len(data2)))
    return valid_range

def cal_f0_diff(input_path: str, input_path2: str) -> np.ndarray:
    data, sr = load_file(input_path)
    data2, sr2 = load_file(input_path2)
    
    padded_data, padded_data2 = padding(data, data2)
    f0, _ = pw.harvest(padded_data, sr)
    f02, _ = pw.harvest(padded_data2, sr)


    # find the valid range of the two data
    valid_range = find_valid_range(f0, f02)

    print(np.mean(f0[valid_range]))
    print(np.mean(f02[valid_range]))

    # ignore the invalid range
    diff = np.abs(f0[valid_range] - f02[valid_range])
    
    # find indices of non-zero elements in both diff and f0[valid_range]
    non_zero_indices_diff = np.nonzero(diff)
    non_zero_indices_f0 = np.nonzero(f0[valid_range])

    # ensure both arrays have the same length
    min_length = min(len(non_zero_indices_diff[0]), len(non_zero_indices_f0[0]))
    non_zero_indices_diff = non_zero_indices_diff[0][:min_length]
    non_zero_indices_f0 = non_zero_indices_f0[0][:min_length]

    # calculate semitone as ratio between f0 and f02, and clip it between 0 and 2
    semitone = 2 ** (np.log2(diff[non_zero_indices_diff]) - np.log2(f0[valid_range][non_zero_indices_f0]))
    semitone = np.mean(np.clip(semitone, 0, 2))

    return diff, abs(np.mean(diff)), semitone


if __name__ == '__main__':
    input_path = 'angry_1_pretrain.wav'
    input_path2 = 'cry_4_pretrain_happy_f0_shifted_0.8.wav'

    diff, mean, semitone = cal_f0_diff(input_path, input_path2)
    print(diff.shape, mean, semitone)
