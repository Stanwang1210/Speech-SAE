
python -m data_utils.preprocess \
    --data_config configs/data_config_accent.yaml 
    
CUDA_VISIBLE_DEVICES=0 python -m data_utils.feauture_extracter \
    --data_config configs/extract_accent.yaml 