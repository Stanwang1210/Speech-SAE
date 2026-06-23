# Speech-SAE

This project studies the interpretability of neural audio codecs (NACs) in speech systems. In particular, we focus on how accent information is encoded in dense NAC representations and use sparse autoencoders (SAEs) to decompose them into sparse, interpretable activations. This work builds on top of Codec-SUPERB and uses a PyTorch implementation of top-k SAEs. We further quantify task-level interpretability across multiple NAC models and SAE configurations, and analyze whether accent is represented more in activation magnitudes or activation positions. Our goal is to better understand NAC representations and support more interpretable speech applications.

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
