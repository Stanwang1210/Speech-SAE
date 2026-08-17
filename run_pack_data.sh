total_split=8
data_root_dir=data/voxprofile
feature_dir=codec_temporal

# for codec_name in "encodec_24k_1_5bps"; do 
# for codec_name in  "mimi" "dac_24k" "speech_tokenizer_16k" "encodec_24k_6bps" "encodec_24k_12bps" "encodec_24k_1_5bps"; do 
for codec_name in  "dac_24k" "speech_tokenizer_16k" "encodec_24k_6bps"; do 
    for split in train sae_validation test ; do

        python data_utils/create_temporal_shards.py \
        ${data_root_dir}/${split}/${feature_dir}_${codec_name} \
        ${data_root_dir}/${split}/${feature_dir}_shards/${codec_name}
    done
    wait
    echo "All temporal shards for codec ${codec_name} created successfully."
done

wait
echo "All data packing jobs finished successfully."