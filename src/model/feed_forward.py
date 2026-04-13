import torch
import torch.nn as nn

class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model: int = 256, d_ff: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input shape:  [Batch, Seq_Len, d_model]
        Output shape: [Batch, Seq_Len, d_model]
        """
        expanded = self.activation(self.w_1(x))
        dropped = self.dropout(expanded)
        output = self.w_2(dropped)
        
        return output
