
python -m data_utils.preprocess \
    --data_config configs/data_config_voxprofile.yaml 
    
CUDA_VISIBLE_DEVICES=1 python -m data_utils.feature_extracter \
    --data_config configs/extract_voxprofile.yaml

data_dir=data/voxprofile
exp_dir=exp/voxprofile_accent
codec_name=encodec_24k_6bps
CUDA_VISIBLE_DEVICES=1 python -m src.train \
    --train_config configs/train_sae_voxprofile.yaml \
    --data_dir ${data_dir} \
    --codec_name ${codec_name} \
    --exp_dir ${exp_dir} \
    --n_latent 1024 \
    --k 64 