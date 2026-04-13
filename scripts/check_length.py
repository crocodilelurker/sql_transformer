import json
from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file("../data/sql_tokenizer.json")
max_len = 0

print("Scanning all 30,000 rows to find the longest sentence...")

with open("../data/sql_dataset_30k.json", 'r', encoding='utf-8') as f:
    for line in f:
        row = json.loads(line)
        text = f"context: {row['context']} question: {row['question']}"
        
        token_count = len(tokenizer.encode(text).ids)
        if token_count > max_len:
            max_len = token_count

print(f"\nThe absolute longest sentence in our dataset is: {max_len} tokens!")

#for this the result is 208  token let the max seq len be 128 no issues
