data_dir=data/voxprofile
exp_dir=exp/voxprofile_accent


cuda_idx=2
for codec_name in "mimi" "speech_tokenizer_16k" "dac_24k" "encodec_24k_1_5bps" "encodec_24k_6bps" "encodec_24k_12bps"; do
# for codec_name in "mimi" ; do
# codec_name=mimi

    if [[ "${codec_name}" == "encodec_24k_6bps" || "${codec_name}" == "encodec_24k_12bps" || "${codec_name}" == "encodec_24k_1_5bps" ]]; then
        d_model=128
    elif [ ${codec_name} == "mimi" ]; then
        d_model=512
    elif [[ "${codec_name}" == "speech_tokenizer_16k" || "${codec_name}" == "dac_24k" ]]; then
        d_model=1024
    else
        echo "Unsupported codec_name: ${codec_name}"
        exit 1
    fi

    n_latents=($((d_model * 2)) $((d_model * 5)) $((d_model * 10)) $((d_model * 20)))
    # n_latents=($((d_model * 2))  $((d_model * 5)))
    pids=()
    for n_latent in "${n_latents[@]}"; do
        k_list=($((d_model / 2)) $((d_model / 4)) $((d_model / 10)) $((d_model / 20)) )

        for k in "${k_list[@]}"; do
            echo "Inference SAE with n_latent=${n_latent} and k=${k} using codec ${codec_name} on CUDA device ${cuda_idx}"
            CUDA_VISIBLE_DEVICES=${cuda_idx} python -m src.train \
                --data_dir ${data_dir} \
                --codec_name ${codec_name} \
                --exp_dir ${exp_dir} \
                --n_latent ${n_latent} \
                --k ${k} \
                --do_test_only \
                --train_config configs/train_sae_voxprofile.yaml &
            pids+=($!)
        done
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

    echo "All inference jobs finished successfully."

    pids=()
    for n_latent in "${n_latents[@]}"; do
        k_list=($((d_model / 2)) $((d_model / 4)) $((d_model / 10)) $((d_model / 20)))

        for k in "${k_list[@]}"; do
            echo "Run LR with n_latent=${n_latent} and k=${k} using codec ${codec_name} "
            python -m src.logistic_regression \
                ${data_dir} \
                ${exp_dir}/${codec_name}_nlatent${n_latent}_k${k} &
            pids+=($!)
        done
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
done