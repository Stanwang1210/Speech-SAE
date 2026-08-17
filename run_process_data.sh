# python -m data_utils.preprocess \
#     --data_config temporal_config/data_config_voxprofile.yaml 


# Extract Dac data

total_split=8
data_root_dir=data/voxprofile
feature_dir=codec_temporal
# CUDA_VISIBLE_DEVICES=0 python -m data_utils.feature_extracter \
    # --data_config temporal_config/extract_voxprofile.yaml \
# python data_utils/split_dac_wav.py ${total_split} ${data_root_dir}

# for split_index in $(seq 0 3); do
#     CUDA_VISIBLE_DEVICES=2 python -m data_utils.feature_extracter \
        # --data_config temporal_config/extract_voxprofile_dac.yaml \
        # --split_index ${split_index} \
        # --multiprocess &
# done
# for split_index in $(seq 4 7); do
#     CUDA_VISIBLE_DEVICES=3 python -m data_utils.feature_extracter \
#         --data_config temporal_config/extract_voxprofile_dac.yaml \
#         --split_index ${split_index} \
#         --multiprocess &
# done

# wait


# python data_utils/combine_dac_wav.py ${total_split} ${data_root_dir} ${feature_dir}

for codec_name in dac_24k encodec_24k_6bps mimi speech_tokenizer_16k ; do
    python data_utils/split_logistic_train.py ${codec_name} ${feature_dir}
    # python data_utils/pack_data.py ${codec_name} ${data_root_dir} ${feature_dir}
done
