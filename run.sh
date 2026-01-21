
# python -m data_utils.preprocess \
#     --data_config configs/data_config_accent.yaml 
    
# CUDA_VISIBLE_DEVICES=2 python -m data_utils.feauture_extracter \
#     --data_config configs/extract_accent.yaml

CUDA_VISIBLE_DEVICES=2 python -m data_utils.load_feature \
    --data_config configs/train_sae_accent.yaml