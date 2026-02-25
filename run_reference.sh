exp_dir=exp/voxprofile_accent
data_dir=data/voxprofile
codec_names=("mimi" "encodec_24k_1_5bps" "encodec_24k_6bps" "encodec_24k_12bps" "dac_24k" "speech_tokenizer_16k")
pids=()
echo "Running LR Reference results for exp_dir: ${exp_dir} and data_dir: ${data_dir}"
for codec_name in "${codec_names[@]}"; do

    echo "Run LR Reference result with codec ${codec_name} "
    python -m src.logistic_regression \
        ${data_dir} \
        ${exp_dir}/${codec_name}_reference &
    pids+=($!)
done

echo "Waiting for ${#pids[@]} jobs..."
failed=0
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
        failed=1
    fi
done

if [ "$failed" -ne 0 ]; then
    echo "Some jobs failed."
    exit 1
fi

echo "All LR jobs finished successfully."