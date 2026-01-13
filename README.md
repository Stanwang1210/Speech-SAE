# Speech-SAE

This project is on the interpretability of ASR systems (like Whisper). We aim to localize speech features such as age, gender, and accent in ASR systems. Novel mechanistic interpretability tools like sparse autoencoders will be used. Then, we aim to steer those features. 


# Preprocess Data
```
cd /data2/shihheng/Speech-SAE
python -m data_utils.preprocess --data_config <path/to/config.yaml>
```