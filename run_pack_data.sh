data_dir=data/voxprofile

# for codec_name in "encodec_24k_1_5bps"; do 
# for codec_name in  "mimi" "dac_24k" "speech_tokenizer_16k" "encodec_24k_6bps" "encodec_24k_12bps" "encodec_24k_1_5bps"; do 
for codec_name in  "mimi"; do 

    python -m data_utils.pack_data \
       ${codec_name} \
       ${data_dir} &
done

wait
echo "All data packing jobs finished successfully."