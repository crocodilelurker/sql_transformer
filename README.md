you can change the dataset sampling currently 30K 
change it at ./scripts/prepare_data.py  -> line 14 n = 10000

you can change the vocab size , currently 5K (sweet spot)
change it at  ./src/tokenizer.py -> line 33 vocab_size=5000

post anychange make sure to run prepare_data then tokenizer.py then train the model again

Run the system_check script to know your system is compatible for training or not

Run check_length.py from ./scripts/check_length.py as it will give the answer if its around 80 then
we can save a lot of compute by decreasing max_len_seq else we can follow standard at 128


old requriement
aiohappyeyeballs==2.6.1
aiohttp==3.13.5
aiosignal==1.4.0
altair==6.0.0
annotated-doc==0.0.4
anyio==4.13.0
attrs==26.1.0
blinker==1.9.0
cachetools==7.0.5
certifi==2026.2.25
charset-normalizer==3.4.7
click==8.3.2
colorama==0.4.6
datasets==4.8.4
dill==0.4.1
filelock==3.25.2
frozenlist==1.8.0
fsspec==2026.2.0
gitdb==4.0.12
GitPython==3.1.46
h11==0.16.0
hf-xet==1.4.3
httpcore==1.0.9
httpx==0.28.1
huggingface_hub==1.9.0
idna==3.11
Jinja2==3.1.6
jsonschema==4.26.0
jsonschema-specifications==2025.9.1
markdown-it-py==4.0.0
MarkupSafe==3.0.3
mdurl==0.1.2
mpmath==1.3.0
multidict==6.7.1
multiprocess==0.70.19
narwhals==2.19.0
networkx==3.6.1
numpy==2.4.4
packaging==26.0
pandas==3.0.2
pillow==12.1.1
propcache==0.4.1
protobuf==7.34.1
pyarrow==23.0.1
pydeck==0.9.1
Pygments==2.20.0
python-dateutil==2.9.0.post0
PyYAML==6.0.3
referencing==0.37.0
requests==2.33.1
rich==14.3.3
rpds-py==0.30.0
shellingham==1.5.4
six==1.17.0
smmap==5.0.3
streamlit==1.56.0
sympy==1.13.1
tenacity==9.1.4
tokenizers==0.22.2
toml==0.10.2
torch==2.5.1+cu121
torchaudio==2.5.1+cu121
torchvision==0.20.1+cu121
tornado==6.5.5
tqdm==4.67.3
typer==0.24.1
typing_extensions==4.15.0
tzdata==2026.1
urllib3==2.6.3
watchdog==6.0.0
xxhash==3.6.0
yarl==1.23.0
