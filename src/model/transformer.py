import torch
import torch.nn as nn

from .encoder import Encoder
from .decoder import Decoder

class Seq2SeqTransformer(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 256, num_layers: int = 4, num_heads: int = 8, d_ff: int = 1024, max_seq_len: int = 128, dropout: float = 0.1, pad_idx: int = 0):
        super().__init__()
        
        self.encoder = Encoder(vocab_size, d_model, num_layers, num_heads, d_ff, max_seq_len, dropout)
        self.decoder = Decoder(vocab_size, d_model, num_layers, num_heads, d_ff, max_seq_len, dropout)
        self.pad_idx = pad_idx

    def make_src_mask(self, src: torch.Tensor) -> torch.Tensor:
        
        src_mask = (src != self.pad_idx).unsqueeze(1).unsqueeze(2)
        return src_mask

    def make_tgt_mask(self, tgt: torch.Tensor) -> torch.Tensor:
       
        seq_len = tgt.size(1)
        
        
        tgt_pad_mask = (tgt != self.pad_idx).unsqueeze(1).unsqueeze(2)
        
        
        tgt_sub_mask = torch.tril(torch.ones((seq_len, seq_len), device=tgt.device)).bool()
        tgt_mask = tgt_pad_mask & tgt_sub_mask
        return tgt_mask

    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        src_mask = self.make_src_mask(src)
        tgt_mask = self.make_tgt_mask(tgt)
        enc_src = self.encoder(src, src_mask)
        output = self.decoder(tgt, enc_src, src_mask, tgt_mask)
        
        return output
