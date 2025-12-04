from typing import Dict, List, Tuple
import os
from symtable import symtable
from tl2ctl import askForService
import dataset.chsr as chsr
import json

class tw_frontend():
    def __init__(self):
        self.punc = "：，；。？！“”‘’':,;.?!"


    def _get_initials_finals(self, sentence: str) -> Tuple[List[List[str]], bool]:
        initials = []
        finals = [] 

        sentence = sentence.replace("0", "")

        orig_initials, orig_finals = self._cut_vowel(sentence)
        for c, v in zip(orig_initials, orig_finals):
            if c and c not in self.punc:
                initials.append(c+'-')
            else:
                initials.append(c)
            if v not in self.punc:
                finals.append(v)
            else:
                finals.append(v)
    
        return initials, finals, True

    def _g2p(self, sentences: List[str]) -> Tuple[List[List[str]], bool]:
        phones_list = []

        initials, finals, status = self._get_initials_finals(sentences)
        if status == False:
            return [], False
        for c, v in zip(initials, finals):
            if c and c not in self.punc:
                phones_list.append(c)
            if c and c in self.punc:
                phones_list.append('sp')
            if v and v not in self.punc:
                phones_list.append(v)
        
        return phones_list, True
    
    def _cut_vowel(self, sentence):
        vowel_list = ['a', 'e', 'i', 'o', 'u']
        initials = []
        finals = []
        flag = True
        word_lst = sentence.split()
        for word in word_lst:
            if word in self.punc:
                initials.append(word)
                finals.append('')
                
            for i, char in enumerate(word):
                if char in vowel_list:
                    initials.append(word[: i].strip())
                    finals.append(word[i :].strip())
                    flag = False
                    break
            if flag:
                for i, char in enumerate(word):
                    if char in ['m', 'n']:
                        initials.append(word[: i].strip())
                        finals.append(word[i :].strip())
                        flag = False
                        break
            flag = True

        return initials, finals

    def get_phonemes(self, sentence: str) -> List[str]:
        phonemes, status = self._g2p(sentence)
        if status == False:
            return [], False
        r = ''
        for p in phonemes:
            if len(r) == 0:
                r = p
            else:
                if r[-1].isdigit():
                    r = f'{r} {p}'
                else:
                    r = f'{r}{p}'
            r = r.strip()
            
        return r, True
    
if __name__ == "__main__":
    target_sr = 22050
    tw = tw_frontend()
    if os.path.exists('dataset/train.txt'):
        os.remove('dataset/train.txt')
    
    if os.path.exists('dataset/val.txt'):
        os.remove('dataset/val.txt')
        
    base_dir = os.path.abspath('wang')
    rewrite_time = 100
    
    json_files = [f for f in os.listdir(base_dir) if f.endswith('.json')]
    train_file = json_files[:int(len(json_files)*0.8)]
    test_file = json_files[int(len(json_files)*0.8):]
    for f in train_file:
        with open(os.path.join(base_dir, f), 'r', encoding='utf8') as file:
            word = json.load(file)
            word = word['tailou']
        with open(f'dataset/train.txt', 'a', encoding='utf8') as file:
            line, _ = tw.get_phonemes(word)
            wav_path = os.path.join(base_dir, f.replace('.json', '.wav'))
            if not os.path.exists(wav_path):
                continue
            chsr.chfi(wav_path, wav_path, target_sr=target_sr)
            for i in range(rewrite_time):
                file.write(f'{wav_path}|35|TW|{line}\n')
    
    for f in test_file:
        with open(os.path.join(base_dir, f), 'r', encoding='utf8') as file:
            word = json.load(file)
            word = word['tailou']
        with open(f'dataset/val.txt', 'a', encoding='utf8') as file:
            line, _ = tw.get_phonemes(word)
            wav_path = os.path.join(base_dir, f.replace('.json', '.wav'))
            if not os.path.exists(wav_path):
                continue
            chsr.chfi(wav_path, wav_path, target_sr=target_sr)
            for i in range(rewrite_time):
                file.write(f'{wav_path}|35|TW|{line}\n')          
    # basedir = f'/home/p76111652/Linux_DATA/synthesis/model/finetune/M90/output_wav'
    # if os.path.exists('dataset/train.txt'):
    #     os.remove('dataset/train.txt')
    # if os.path.exists('dataset/val.txt'):
    #     os.remove('dataset/val.txt')

    # files = os.listdir(basedir)
    # files = [file for file in files if file.endswith('.wav')]
    # train_files = files[:int(len(files)*0.8)]
    # test_files = files[int(len(files)*0.8):]

    # bad_list = list(set(['ing02', 'l0', 'ong02', 'ik08', 'iong02', 'ian07', 'on03', 'ian03', 'om01', 'ian03', 'a0h', 'iok08'] + ['ik04', 'ing05', 'ing01', 'ong05', 'iok04', 'ing07', 'ong01', 'ing03', 'iong07', 'iat08', 'mngh08', 'ok04', 'iong01', 'ong03', 'ok04', 'onnh04', 'iok04', 'ooh08', 'iat04', 'iooh04', 'ian05', 'onn02', 'auh04', 'uinn03', 'ian05'] + ['ian01', 'ong07', 'ok08', 'ian02', 'onn03'] + ['iooh04', 'ian05', 'onn02', 'auh04', 'uinn03', 'uih04']))
    # bad_cnt = 0
    # for file in train_files:
    #     trn_file = os.path.join(basedir.replace("output_wav", "output_trn"), file.replace(".wav", ".wav.trn")).replace("M90_", "_audio_")
    #     if not os.path.exists(trn_file):
    #         print(f'File {trn_file} not found')
    #         continue    
    #     with open(trn_file, 'r') as f:
    #         line = f.readlines()[1]
    #         with open(f'dataset/train.txt', 'a', encoding='utf8') as f:
    #             flag = 0
    #             line = askForService(tai_luo=line)
    #             print(f'line: {line}')
    #             line, _ = tw.get_phonemes(line)
    #             for each in bad_list:
    #                 if each in line:
    #                     flag = 1
    #                     continue
    #             if flag == 1:
    #                 bad_cnt += 1
    #                 continue
    #             else:
    #                 f.write(f'{os.path.join(basedir, file)}|0|{line}\n')


    # for file in test_files:
    #     trn_file = os.path.join(basedir.replace("output_wav", "output_trn"), file.replace(".wav", ".wav.trn")).replace("M90_", "_audio_")
    #     if not os.path.exists(trn_file):
    #         print(f'File {trn_file} not found')
    #         continue    
    #     with open(trn_file, 'r') as f:
    #         line = f.readlines()[1]
    #         with open(f'dataset/val.txt', 'a', encoding='utf8') as f:
    #             line = askForService(tai_luo=line)
    #             line, _ = tw.get_phonemes(line)

    #             flag = 0
    #             for each in bad_list:
    #                 if each in line:
    #                     flag = 1
    #                     continue
    #             if flag == 1:
    #                 bad_cnt += 1
    #                 continue
    #             else:
    #                 f.write(f'{os.path.join(basedir, file)}|0|{line}\n')

    # print(f'Bad count: {bad_cnt}')
    # print(f'Finish')
