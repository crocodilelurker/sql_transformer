import json
import torch
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer

class SQLDataset(Dataset):
    def __init__(self, data_path, tokenizer_path, max_seq_len=128):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.pad_token_id = self.tokenizer.token_to_id("[PAD]")
        self.sos_token_id = self.tokenizer.token_to_id("[SOS]")
        self.eos_token_id = self.tokenizer.token_to_id("[EOS]")
        self.data = []
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                self.data.append(json.loads(line))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data[index]
        encoder_text = f"context: {row['context']} question: {row['question']}"
        encoder_tokens = self.tokenizer.encode(encoder_text).ids

        answer_tokens = self.tokenizer.encode(row['answer']).ids

        decoder_input = [self.sos_token_id] + answer_tokens
        target = answer_tokens+[self.eos_token_id] 

        encoder_input = self._pad_sequence(encoder_tokens)
        decoder_input = self._pad_sequence(decoder_input)
        target = self._pad_sequence(target)

        return {
            "encoder_input":torch.tensor(encoder_input,dtype = torch.long),
            "decoder_input":torch.tensor(decoder_input, dtype = torch.long),
            "target":torch.tensor(target,dtype = torch.long)
        }

    def _pad_sequence(self, sequence):
        if(len(sequence) > self.max_seq_len):
            return sequence[:self.max_seq_len]
        pad_length = self.max_seq_len - len(sequence)
        final = sequence + [self.pad_token_id]*pad_length
        return final
