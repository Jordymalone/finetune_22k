import logging
from zh_vowel import cut_vowel
from tw_cut import tw_frontend
from en import english_cleaners2

# from style_gen import style_gen
import os
import argparse
import dataset.chsr as chsr
import librosa
import wave

# Initialize logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

def get_symbols():
    logging.info("Getting symbols for phoneme processing.")
    _pad        = '_'
    _punctuation = ';:,.!?¡¿—…-"«»“” '
    _tone = '0123456789'
    _sym = [' ', '!', ',', '.', '?', 'a', 'b', 'd', 'e', 'f', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'r', 's', 't', 'u', 'v', 'w', 'x', 'z', 'ae', 'ð', 'ŋ', 'ɐ', 'ɑ', 'ɔ', 'ə', 'ɚ', 'ɛ', 'ɜ', 'ɡ', 'ɪ', 'ɲ', 'ɹ', 'ɾ', 'ʃ', 'ʊ', 'ʌ', 'ʒ', 'ʔ', 'ˈ', 'ˌ', 'ː', '̩', 'θ', 'ᵻ']

    try:
        with open(f'filelists/tw_1220_kaldi_300_noise/lang_phones.txt','r',encoding='utf-8') as f:
            phonemes = f.readlines()
            phonemes = [p.strip() for p in phonemes]
    except Exception as e:
        logging.error(f"Failed to read phonemes from file: {e}")
        phonemes = []

    symbols = list(phonemes) + [_pad] + list(_punctuation) + list(_tone)
    symbols += _sym * 2
    SPACE_ID = symbols.index(" ")
    logging.info("Symbols loaded successfully.")
    return symbols

def args_parser() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default=None, help="Input file path")
    parser.add_argument("--gender", type=str, default=None, help="Speaker gender")
    parser.add_argument("--language", type=str, default=None, help="Language of the text")
    parser.add_argument("--id", type=str, default=None, help="id of the speaker")
    parser.add_argument("--repeat", type=str, default=None, help="repeat times of training data")
    parser.add_argument("--limit", type=int, default=None, help="Limit of utterances to process")
    args = parser.parse_args()

    if args.input is None:
        logging.error("No input file path provided.")
        raise ValueError("Please provide input file path")
    return args

def get_sample_rate(file_path):
    try:
        with wave.open(file_path, 'r') as wf:
            samplerate = wf.getframerate()
        logging.info(f"Sample rate for {file_path} is {samplerate} Hz.")
        return samplerate
    except Exception as e:
        logging.error(f"Error getting sample rate from {file_path}: {e}")
        return None

def get_phonemes(txt_path: os.path, language) -> str:
    try:
        with open(txt_path, "r", encoding='utf-8') as f:
            content = f.readlines()[0].strip() # for F06 取第三行
        if len(content) == 0:
            logging.warning(f"File {txt_path} is empty, ignored.")
            return ""

        logging.info(f"Extracting phonemes for file {txt_path} with language {language}.")
        if language == 'ZH':
            return cut_vowel(content)
        if language == 'TW':
            tw = tw_frontend()
            final_return = tw.get_phonemes(content)[0]
            print(final_return)
            return final_return
        if language == 'EN':
            return english_cleaners2(content)
    except Exception as e:
        logging.error(f"Failed to get phonemes from {txt_path}: {e}")
        return ""

def write_dataset(input_path: os.path, gender: str, language: str, id: int, repeat: int, limit: int) -> None:
    logging.info("Starting to write dataset.")
    target_sr = 22050
    base_path = os.path.join(os.getcwd(), "dataset")
    train_path = os.path.join(base_path, "train.txt")
    val_path = os.path.join(base_path, "val.txt")
    symbols = get_symbols()

    if not os.path.exists(input_path):
        logging.error(f"Input path {input_path} does not exist.")
        return

    wav_files = [f for f in os.listdir(input_path) if f.endswith(".wav")]
    if not wav_files:
        logging.warning(f"No .wav files found in the input directory {input_path}.")
        return

    if limit is not None:
        wav_files = wav_files[:limit]

    train_files = wav_files[:int(len(wav_files)*0.8)]
    val_files = wav_files[int(len(wav_files)*0.8):]

    gender_dict = {
        'F' : 1242,
        'M' : 1241
    }

    write_id = gender_dict.get(gender, None)
    if write_id is None:
        logging.warning(f"Gender {gender} not recognized. Using default id.")
        write_id = 0

    if id is not None:
        write_id = id

    if repeat is not None:
        repeat = int(repeat)

    for wav in wav_files:
        wav_path = os.path.join(input_path, wav)
        txt_path = wav_path.replace(".wav", ".txt")
        if not os.path.exists(txt_path):
            logging.warning(f"File {txt_path} not found, ignored.")
            continue

        phonemes = get_phonemes(txt_path, language)
        if not phonemes:
            continue

        found_invalid_phoneme = False
        for each in phonemes.split():
            if each not in symbols and not language == 'EN':
                logging.warning(f"Phoneme {each} not found in symbols, ignored.")
                found_invalid_phoneme = True
                break
        if found_invalid_phoneme:
            continue

        sr = get_sample_rate(wav_path)
        if sr is None:
            continue

        if int(sr) != target_sr:
            logging.info(f"Resampling {wav_path} to {target_sr} Hz.")
            chsr.chfi(wav_path, wav_path, target_sr=target_sr)

        # if not os.path.exists(wav_path.replace(".wav", ".wav.npy")):
        #     logging.info(f"Saving style vector for {wav_path}.")
        #     style_gen.save_style_vector(wav_path=wav_path)

        if wav in train_files:
            with open(train_path, "a", encoding='utf8') as f:
                if repeat is not None:
                    for i in range(0, repeat):
                        f.write(f"{wav_path}|{write_id}|{language}|{phonemes}\n")
                else:
                    f.write(f"{wav_path}|{write_id}|{language}|{phonemes}\n")
        else:
            with open(val_path, "a", encoding='utf8') as f:
                f.write(f"{wav_path}|{write_id}|{language}|{phonemes}\n")
    logging.info("Dataset writing completed.")

if __name__ == "__main__":
    try:
        args = args_parser()
        logging.info(f"Input file path: {args.input}")
        write_dataset(args.input, args.gender, args.language, args.id, args.repeat, args.limit)
        logging.info("Done!")
    except Exception as e:
        logging.error(f"Script failed with error: {e}")
