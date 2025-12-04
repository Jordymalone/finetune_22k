from zh_vowel import cut_vowel
import os
import argparse
import dataset.chsr as chsr
import librosa

def args_parser() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default=None, help="Input file path")
    args = parser.parse_args()

    if args.input is None:
        raise ValueError("Please provide input file path")
    return args


def write_dataset(input_path: os.path) -> None:
    target_sr = 22050
    base_path = os.path.join(os.getcwd(), "dataset")
    train_path = os.path.join(base_path, "train.txt")
    val_path = os.path.join(base_path, "val.txt")

    if os.path.exists(train_path):
        os.remove(train_path)
    if os.path.exists(val_path):
        os.remove(val_path)

    wav_files = [f for f in os.listdir(input_path) if f.endswith(".wav")]
    train_files = wav_files[:int(len(wav_files)*0.8)]
    val_files = wav_files[int(len(wav_files)*0.8):]

    for wav in wav_files:
        wav_path = os.path.join(input_path, wav)
        txt_path = wav_path.replace(".wav", ".txt")
        if not os.path.exists(txt_path):
            print(f"File {txt_path} not found, ignored.")
            continue
        
        with open(txt_path, "r", encoding='utf8') as f:
            txt = f.readlines()[0].strip()
        
        if len(txt) == 0:
            print(f"File {txt_path} is empty, ignored.")
            continue
            
        phonemes = cut_vowel(txt)
        
        if wav in train_files:
            # before writing, resample the wav file to 16kHz if it's not    
            chsr.chfi(wav_path, wav_path, target_sr=target_sr)
            with open(train_path, "a", encoding='utf8') as f:
                f.write(f"{wav_path}|4690|ZH|{phonemes}\n")
        else:
            chsr.chfi(wav_path, wav_path, target_sr=target_sr)
            with open(val_path, "a", encoding='utf8') as f:
                f.write(f"{wav_path}|4690|ZH|{phonemes}\n")

                
if __name__ == "__main__":
    args = args_parser()
    print("Input file path:", args.input)
    write_dataset(args.input)
    print("Done!")