# Speech-SAE

This project is on the interpretability of ASR systems (like Whisper). We aim to localize speech features such as age, gender, and accent in ASR systems. Novel mechanistic interpretability tools like sparse autoencoders will be used. Then, we aim to steer those features. 

## Install
```
cd Speech-SAE
pip install -r requirements.txt

git clone https://github.com/voidful/Codec-SUPERB.git
cd Codec-SUPERB
pip install -e .
```

## Preprocess Data
```
cd Speech-SAE
python -m data_utils.preprocess --data_config <path/to/config.yaml>
```

## Extract waveform to code
```
CUDA_VISIBLE_DEVICES=0 python -m data_utils.feature_extracter \
    --data_config <path/to/config.yaml>
```

## Load extract code into embedding
```
CUDA_VISIBLE_DEVICES=0 python -m data_utils.load_feature \
    --data_config <path/to/config.yaml>
```

## Run the whole pipeline
```
bash run.sh
```
## Run the SAE training
```
bash run_train_sae.sh
```
