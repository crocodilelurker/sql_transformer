import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tokenizers import Tokenizer
import os

from src.model.transformer import Seq2SeqTransformer
from src.data.dataset import SQLDataset

def train():
    print("=== INITIALIZING AI TRAINING ENGINE ===")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Hardware selected: {device.type.upper()}")
    
    DATA_FILE = "data/sql_dataset_30k.json" 
    TOKENIZER_FILE = "data/sql_tokenizer.json"
    
    BATCH_SIZE = 8        
    EPOCHS = 5           
    LEARNING_RATE = 1e-4  
    MAX_SEQ_LEN = 128
    
    print("Loading Conveyor Belt...")
    dataset = SQLDataset(DATA_FILE, TOKENIZER_FILE, max_seq_len=MAX_SEQ_LEN)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    pad_idx = dataset.pad_token_id
    vocab_size = dataset.tokenizer.get_vocab_size()
    
    print("Booting up the Transformer...")
    model = Seq2SeqTransformer(vocab_size=vocab_size, pad_idx=pad_idx).to(device)
    
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    print("\n STARTING TRAINING...")
    model.train() 
    
    for epoch in range(EPOCHS):
        total_loss = 0
        
        for batch_idx, batch in enumerate(dataloader):
            src = batch['encoder_input'].to(device)
            tgt_input = batch['decoder_input'].to(device)
            tgt_real_answer = batch['target'].to(device)
            
            logits = model(src, tgt_input)
            
            logits_reshaped = logits.view(-1, vocab_size)
            target_reshaped = tgt_real_answer.view(-1)
            
            loss = criterion(logits_reshaped, target_reshaped)
            
            optimizer.zero_grad() 
            loss.backward()       
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()      
            
            total_loss += loss.item()
            if batch_idx % 500 == 0:
                print(f"Epoch [{epoch+1}/{EPOCHS}] | Batch {batch_idx}/{len(dataloader)} | Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / len(dataloader)
        print(f" Epoch {epoch+1} Complete! Average Loss: {avg_loss:.4f}\n")
    
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/sql_transformer_v1.pth")
    print(" training complete Brain saved to models/sql_transformer_v1.pth")

if __name__ == "__main__":
    train()