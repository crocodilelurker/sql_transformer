you can change the dataset sampling currently 30K 
change it at ./scripts/prepare_data.py  -> line 14 n = 10000

you can change the vocab size , currently 5K (sweet spot)
change it at  ./src/tokenizer.py -> line 33 vocab_size=5000

post anychange make sure to run prepare_data then tokenizer.py then train the model again

Run the system_check script to know your system is compatible for training or not

Run check_length.py from ./scripts/check_length.py as it will give the answer if its around 80 then
we can save a lot of compute by decreasing max_len_seq else we can follow standard at 128
