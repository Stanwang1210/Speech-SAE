
# python -m data_utils.preprocess \
#     --data_config configs/data_config_voxprofile_other.yaml 

CUDA_VISIBLE_DEVICES=1 python -m data_utils.feature_extracter \
    --data_config configs/extract_voxprofile_other.yaml \
# pids=()

# for split_index in {0..7}; do
#     CUDA_VISIBLE_DEVICES=1 python -m data_utils.feature_extracter \
#         --data_config configs/extract_voxprofile_other_dac.yaml \
#         --split_index ${split_index} \
#         --multiprocess &
#     pids+=($!)
# done

# echo "Waiting for ${#pids[@]} jobs..."
# failed=0
# for pid in "${pids[@]}"; do
#     if ! wait "$pid"; then
#         failed=1
#     fi
# done

# if [ "$failed" -ne 0 ]; then
#     echo "Some jobs failed."
#     exit 1
# fi

# echo "All jobs finished."

# data_dir=data/voxprofile
# exp_dir=exp/voxprofile_accent
# codec_name=encodec_24k_6bps
# CUDA_VISIBLE_DEVICES=1 python -m src.train \
#     --train_config configs/train_sae_voxprofile.yaml \
#     --data_dir ${data_dir} \
#     --codec_name ${codec_name} \
#     --exp_dir ${exp_dir} \
#     --n_latent 1024 \
#     --k 64 