""" from https://github.com/keithito/tacotron """
from text import cleaners
from text.symbols import symbols
from text.symbols import _sym, base_offset, sym_offset


# Mappings from symbol to numeric ID and vice versa:
_symbol_to_id = {s: i for i, s in enumerate(symbols)}
_id_to_symbol = {i: s for i, s in enumerate(symbols)}


def text_to_sequence(text, cleaner_names, langauge):
  '''Converts a string of text to a sequence of IDs corresponding to the symbols in the text.
    Args:
      text: string to convert to a sequence
      cleaner_names: names of the cleaner functions to run the text through
    Returns:
      List of integers corresponding to the symbols in the text
  '''
  sequence = []
  clean_text = _clean_text(text, cleaner_names)
  for char in clean_text:
    if char == '':
      continue
    symbol_id = symbols.index(char)
    sequence.append(symbol_id)
  return sequence


def cleaned_text_to_sequence(cleaned_text, language):
  '''Converts a string of text to a sequence of IDs corresponding to the symbols in the text.
    Args:
      text: string to convert to a sequence
    Returns:
      List of integers corresponding to the symbols in the text
  '''
  sequence = []
  # 移除多餘的空白
  cleaned_text = cleaned_text.strip().replace("  ", " ")
  
  # [關鍵修正] 
  # 不管 language 傳入的是什麼 (0, 1, 'TW' 等)，一律強制使用空白切割 (split)
  # 這能確保程式將 "dl0" 視為一個音素，而不是拆成 'd', 'l', '0'
  for ph in cleaned_text.split(' '):
    ph = ph.strip()
    if ph == "":
        continue
    try:
      sequence.append(_symbol_to_id[ph])
    except KeyError:
      # 印出錯誤訊息以利除錯
      print(f"[Error] Symbol not found: '{ph}' in text: '{cleaned_text}'")
      # 為了不讓訓練直接崩潰，這裡可以選擇拋出更明確的錯誤，或是 (危險地) 跳過
      # 建議拋出錯誤，因為資料缺字會嚴重影響模型
      raise Exception(f"Phoneme '{ph}' not found in symbols table!")
  
  return sequence


def sequence_to_cleaned_text(sequence, language, symbols):
    '''Converts a sequence of IDs to a string of text corresponding to the symbols.
    Args:
        sequence: list of integers representing the sequence
        language: integer representing the language offset
        symbols: list of symbols used in the conversion
    Returns:
        String corresponding to the sequence of IDs
    '''
    cleaned_text = ''
    base_offset = len(symbols)
    for symbol_id in sequence:
        if symbol_id % base_offset == 0 and symbol_id != 0:
            raise Exception('Invalid symbol ID!')
        char_index = (symbol_id - language * base_offset) % base_offset
        cleaned_text += symbols[char_index]
    return cleaned_text


def _clean_text(text, cleaner_names):
  for name in cleaner_names:
    cleaner = getattr(cleaners, name)
    if not cleaner:
      raise Exception('Unknown cleaner: %s' % name)
    text = cleaner(text)
  return text