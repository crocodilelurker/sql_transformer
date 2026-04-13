import json
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

#BPE Tokenizer Used
def train_tokenizer(data_path,save_path,vocab_size=5000):
    print(f"Initializing BPE Tokenizer (Vocab Size: {vocab_size})...")
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["[PAD]","[UNK]","[SOS]","[EOS]"]
    )
    print(f"reading data from ${data_path}")
    corpus = []
    with open(data_path,'r',encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            corpus.append(row['question'])
            corpus.append(row['context'])
            corpus.append(row['answer'])
    print("training tokenizer")
    tokenizer.train_from_iterator(corpus,trainer)
    tokenizer.save(save_path)
    print(f"Saved tokenizer at :${save_path}")
    return tokenizer

if __name__ == "__main__":
    DATA_FILE = "../data/sql_dataset_30k.json"
    TOKENIZER_SAVE_FILE = "../data/sql_tokenizer.json"
    tokenizer = train_tokenizer(DATA_FILE, TOKENIZER_SAVE_FILE, vocab_size=5000)

    print("\n" + "="*50)
    print("TESTING THE TOKENIZER:")
    test_sentence = "SELECT name FROM students WHERE age > 20"
    encoded = tokenizer.encode(test_sentence)
    print(f"Input:    {test_sentence}")
    print(f"Tokens:   {encoded.tokens}")
    print(f"IDs:      {encoded.ids}")
    print("="*50 + "\n")