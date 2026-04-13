import os 
import pandas as pd
from datasets import load_dataset

def download_and_prepare_data ():
    print("Downloading dataset text to sql")
    dataset  = load_dataset("b-mc2/sql-create-context")

    df = pd.DataFrame(dataset["train"])
    print(f"Loaded ${len(df)} rows ")


    print("Sampling 30K rows ")
    small_df = df.sample(n= 30000, random_state=42)

    os.makedirs("../data",exist_ok=True)


    save_path = "../data/sql_dataset_30k.json"
    small_df.to_json(save_path,orient="records",lines=True)

    print(f"\nSuccess! Dataset saved to: {save_path}")
    print("\n--- Here is what Example #1 looks like ---")
    first_row = small_df.iloc[0]
    print(f"QUESTION: {first_row['question']}")
    print(f"CONTEXT:  {first_row['context']}")
    print(f"ANSWER:   {first_row['answer']}")

if __name__ == "__main__":
    download_and_prepare_data()