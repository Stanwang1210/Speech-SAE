
python -m data_utils.preprocess \
    --data_config configs/data_config_voxprofile.yaml 
    
CUDA_VISIBLE_DEVICES=1 python -m data_utils.feature_extracter \
    --data_config configs/extract_voxprofile.yaml

# CUDA_VISIBLE_DEVICES=1 python -m src.train \
#     --train_config configs/train_sae_voxprofile.yaml