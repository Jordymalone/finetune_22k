import os
import argparse
import torch
import numpy as np
import time
import re
import commons
import utils
from models import SynthesizerTrn
from text.symbols import symbols
from text import cleaned_text_to_sequence

from utils import load_wav_to_torch
from mel_processing import spectrogram_torch
import soundfile as sf  
import tqdm

from pitch_shifter import pitch_shifter

hps = utils.get_hparams_from_file("./logs/finetune_result/config.json")


def process_text(input_text):
    input_text = input_text.lower()
    # output_text = re.sub(r'-', ' ', input_text)
    # output_text = re.sub(r'[^\w\s]', ',', output_text)    
    return input_text


def get_text(text, lang, hps):
    lang_map = {
        'ID' : 0,
        'EN' : 1,
        'TW' : 2,
        'ZH' : 3,
        'HAK' : 4,
        'TZH' : 5
    }
    text_norm = cleaned_text_to_sequence(text, lang_map[lang])
    if hps.data.add_blank:
        text_norm = commons.intersperse(text_norm, 0)
    text_norm = torch.LongTensor(text_norm)
    return text_norm


def load_generator(pth_path: os.path) -> SynthesizerTrn:
    net_g = SynthesizerTrn(
        len(symbols),
        hps.data.filter_length // 2 + 1,
        hps.train.segment_size // hps.data.hop_length,
        n_speakers=hps.data.n_speakers,
        **hps.model).cuda()
    _ = net_g.eval()
    _ = utils.load_checkpoint(pth_path, net_g, None)
    return net_g


def synthesis(text, speaker_id, filename, lang, net_g):
    processed_text = process_text(text)
    result_np_arr = []
    start_time = time.time()
    processed_text = processed_text.replace(", ",",")
    for each in str(processed_text).split(","):
        # prevent None
        if not each:
            continue
        each = each.strip()
        stn_tst = get_text(each, lang, hps)
        with torch.no_grad():
            x_tst = stn_tst.cuda().unsqueeze(0)
            x_tst_lengths = torch.LongTensor([stn_tst.size(0)]).cuda()
            sid = torch.LongTensor([int(speaker_id)]).cuda()
            audio = net_g.infer(x_tst, x_tst_lengths, sid=sid, noise_scale=0.677, noise_scale_w=0.8, length_scale=1.0)[0][0,0].data.cpu().float().numpy()
            result_np_arr.append(audio)

    concatenated_audio = np.concatenate(result_np_arr)
    elapsed_time = time.time() - start_time
    print(f'Elapsed time: {elapsed_time:.3f} sec')
    # write(f"{speaker_id}.wav",48000,concatenated_audio, 'PCM_16')
    sf.write(f"{filename}.wav", concatenated_audio, 22050, 'PCM_16')


def get_audio(filename):
    audio, sampling_rate = load_wav_to_torch(filename)
    audio_norm = audio / 32768.0
    audio_norm = audio_norm.unsqueeze(0)
    spec_filename = filename.replace(".wav", ".spec.pt")
    spec = spectrogram_torch(audio_norm, 1024, 22050, 256, 1024, center=False)
    spec = torch.squeeze(spec, 0)
    torch.save(spec, spec_filename)
    return spec, audio_norm


def vc(reference_path: os.path, net_g, infer_list=None):
    spec, _ = get_audio(reference_path)
    spec = spec.unsqueeze(0).cuda()
    spec_lengths = torch.LongTensor([spec.size(2)]).cuda().float()
    sid_src = torch.LongTensor([0]).cuda()

    with torch.no_grad():
        for i in infer_list:
            sid_tgt1 = torch.LongTensor([i]).cuda()
            audio1 = net_g.voice_conversion(spec, spec_lengths, sid_src=sid_src, sid_tgt=sid_tgt1)[0][0,0].data.cpu().float().numpy()
            # write_path = reference_path.replace("pretrain", f"finetune_{i}.wav")
            write_path = reference_path.replace("_.wav", f"finetuned_{i}.wav")
            sf.write(write_path, audio1, 22050, 'PCM_16')
    

def infer_fromfile(folder, speaker_id, tuneFlag, emotion=None, net_g=None) -> None:
    if tuneFlag:
        file_suffix = "aftertune"
    else:
        file_suffix = "pretrain"

    if emotion:
        # switch case for emotion
        if emotion == 'happy':
            # emo_path = "./emotion_pth/happy_G_200.pth"
            emo_path = './logs/G_200.pth'
            net_g = load_generator(emo_path)
            file_suffix = f"{file_suffix}_happy"

        if emotion == "angry":
            # emo_path = "./emotion_pth/angry_G_1000.pth"
            emo_path = './logs/G_100.pth'
            # emo_path = "./emotion_pth/angry_G_1000.pth"
            net_g = load_generator(emo_path)
            file_suffix = f"{file_suffix}_angry"
        
    
        if emotion == "cry":
            emo_path = "./emotion_pth/cry_G_1000.pth"
            net_g = load_generator(emo_path)
            file_suffix = f"{file_suffix}_cry"

        if emotion == "sad":
            emo_path = "./emotion_pth/sad_G_1000.pth"
            net_g = load_generator(emo_path)
            file_suffix = f"{file_suffix}_cry"
        
        if emotion == "creepy":
            emo_path = "./emotion_pth/creepy_G_500.pth"
            net_g = load_generator(emo_path)
            file_suffix = f"{file_suffix}_creepy"


    if not os.path.exists(f'gen_audio'):
        os.mkdir(f'gen_audio')
    if not os.path.exists(f'gen_audio/{speaker_id}'):
        os.mkdir(f'gen_audio/{speaker_id}')

    english_flag = False
    for f in os.listdir(folder):
        lang = None        
        with open(f'{folder}/{f}', 'r', encoding='utf8') as f:
            text = f.readlines()             
        for t in text:
            try:
                file, lang, word = t.strip().split('|')
            except:
                continue
            filename = os.path.join(os.getcwd(), f'gen_audio/{speaker_id}/{file.replace(".wav","")}_{file_suffix}')
            synthesis(
                text=word, 
                filename=filename, 
                speaker_id=speaker_id, lang=lang,
                net_g=net_g
            )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", default="tom ta hu a da ma sa lah ")
    parser.add_argument("--lang", default="zh")
    parser.add_argument("--sid", default=1)
    
    # remove all part files if exist
    os.system('find ./ -type f -name "*.spec.pt" | xargs -I {} rm "{}"')
    pretrained_path = "./logs/finetune_result/G_0.pth"
    pretrained_path = "./logs/G_500.pth"
    net_g = load_generator(pretrained_path)
    polotics = {
        4670 : "柯文哲",
        4690 : "22k_male",
        4672 : "韓國瑜",
        4684 : "郭台銘",
        4701 : "賴清德",
        4686 : "侯友宜",
        4702 : "22k_female",
        3759 : "MAGIC_DATA_14_4100",
        3760 : "MAGIC_DATA_38_5661",
        3761 : "MAGIC_DATA_16_4658",
        3762 : "MAGIC_DATA_14_4239",
    }

    infer_folder = f'./gen_text/neutral'
    infer_list = [35]
    infer_fromfile(infer_folder , 35, tuneFlag=False, emotion=None, net_g=net_g)   

    # for i in tqdm.tqdm(infer_list):
    #     infer_fromfile(infer_folder, i, tuneFlag=False, emotion=None, net_g=net_g)

    # emotion = "angry"
    # infer_fromfile(infer_folder , 2870, tuneFlag=False, emotion=emotion, net_g=net_g)   

    # # infer_list = polotics.keys()
    # infer_list = [3759, 3760]
    # for i in tqdm.tqdm(infer_list):
    #     infer_fromfile(infer_folder, i, tuneFlag=False, emotion=emotion, net_g=net_g)

    # # # import librosa
    # # # for i in range(0,4708):
    # # #     infer_fromfile(infer_folder, i, tuneFlag=False, emotion=None, net_g=net_g)
    # # #     avg = 0
    # # #     files = 0
    # # #     for file in os.listdir(f'./gen_audio/{i}'):
    # # #         data, sr = pitch_shifter.load_file(f'./gen_audio/{i}/{file}')
    # # #         f0 = pitch_shifter.cal_f0(data, sr)
    # # #         avg += f0
    # # #         files += 1
    # # #     with open(f'speaker_f0.txt', '+a', encoding='utf8') as f:
    # # #         f.write(f"{i} {avg/files}\n")
        
    # # #     os.system(f'rm -rf ./gen_audio/{i}')

    emotion = "happy"
    infer_fromfile(infer_folder , 2, tuneFlag=False, emotion=emotion, net_g=net_g)   
    
    reference_path = "./gen_audio/1901/"
    angry_list = [f for f in os.listdir(reference_path) if "angry" in f]
    cry_list = [f for f in os.listdir(reference_path) if "cry" in f]
    sad_list = [f for f in os.listdir(reference_path) if "sad" in f]
    happy_list = [f for f in os.listdir(reference_path) if "happy" in f]
    creepy_list = [f for f in os.listdir(reference_path) if "creepy" in f]

    semitone = 0.88

    for f in os.listdir(reference_path):
        path = os.path.join(os.getcwd(), reference_path, f)
        newname = path.replace(".wav", f'_pitch_{semitone}.wav')
        data, sr = pitch_shifter.load_file(path)
        shift_audio = pitch_shifter.f0_processing(data, sr=22050, semitone=semitone)
        sf.write(newname, shift_audio, 22050, 'PCM_16')
    
    # # # load pretrained model
    # net_g = load_generator(pretrained_path)

    # angry_list = [f for f in os.listdir(reference_path) if "angry" in f]
    # cry_list = [f for f in os.listdir(reference_path) if "cry" in f]
    # sad_list = [f for f in os.listdir(reference_path) if "sad" in f]
    # happy_list = [f for f in os.listdir(reference_path) if "happy" in f]
    # creepy_list = [f for f in os.listdir(reference_path) if "creepy" in f]

    for f in os.listdir(reference_path):        
        path = os.path.join(os.getcwd(), f'{reference_path}/{f}')
        # if not emotion in f:
        #     continue
        vc(reference_path=path, net_g=net_g, infer_list=infer_list)

    os.system('find ./ -type f -name "*.spec.pt" | xargs -I {} rm "{}"')
    print("Done")