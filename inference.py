import torch
from tokenizers import Tokenizer
import os

from src.model.transformer import Seq2SeqTransformer

def load_model_and_tokenizer():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model onto {device.type.upper()}...")
    tokenizer = Tokenizer.from_file("data/sql_tokenizer.json")
    vocab_size = tokenizer.get_vocab_size()
    
    pad_idx = tokenizer.token_to_id("[PAD]")
    sos_idx = tokenizer.token_to_id("[SOS]")
    eos_idx = tokenizer.token_to_id("[EOS]")
    model = Seq2SeqTransformer(
        vocab_size=vocab_size, 
        d_model=256, 
        num_layers=4, 
        num_heads=8, 
        d_ff=1024, 
        max_seq_len=128, 
        pad_idx=pad_idx
    ).to(device)
    model_path = "models/sql_transformer_v1.pth"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Could not find model weights at {model_path}")
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    return model, tokenizer, device, sos_idx, eos_idx

def generate_sql(model, tokenizer, device, sos_idx, eos_idx, question, context, max_len=50):
    with torch.no_grad():
        input_text = f"context: {context} question: {question}"
        src_ids = tokenizer.encode(input_text).ids
        src_tensor = torch.tensor([src_ids], dtype=torch.long).to(device)
        src_mask = model.make_src_mask(src_tensor)
        memory = model.encoder(src_tensor, src_mask)
        decoder_input = [sos_idx]
        for i in range(max_len):
            tgt_tensor = torch.tensor([decoder_input], dtype=torch.long).to(device)
            tgt_mask = model.make_tgt_mask(tgt_tensor)
            output = model.decoder(tgt=tgt_tensor, memory=memory, src_mask=src_mask, tgt_mask=tgt_mask)
            next_token_logits = output[0, -1, :] 
            next_token_id = next_token_logits.argmax().item()
            decoder_input.append(next_token_id)
            if next_token_id == eos_idx:
                break
        generated_sql = tokenizer.decode(decoder_input[1:])
        generated_sql = generated_sql.replace(" .", ".").replace(" ,", ",")
        return generated_sql

if __name__ == "__main__":
    model, tokenizer, device, sos_idx, eos_idx = load_model_and_tokenizer()
    
    print("\n" + "="*50)
    print("SQL TRANSFORMER ONLINE")
    print("Type exit to quit.")
    print("="*50 + "\n")
    
    while True:
        print("\n--- New Query ---")
        context = input("Enter Table Context ")
        if context.lower() == 'exit': break
        
        question = input("Enter English Question: ")
        if question.lower() == 'exit': break
        
        print("\nGenerating SQL...")
        sql = generate_sql(model, tokenizer, device, sos_idx, eos_idx, question, context)
        
        print(f"\n AI Output: {sql}")