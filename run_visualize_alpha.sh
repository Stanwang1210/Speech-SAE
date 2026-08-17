# for codec_name in "mimi" "dac_24k" "speech_tokenizer_16k" "encodec_24k_6bps" ; do 
cuda_idx="2,3"
for codec_name in "mimi" ; do 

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

    # n_latents=($((d_model * 2)) $((d_model * 5)) $((d_model * 10)) $((d_model * 20)))
    # k_list=($((d_model / 2)) $((d_model / 4)) $((d_model / 10)) $((d_model / 20)))
    n_latent=$((d_model * 10)) 
    k=$((d_model / 10))


    echo "Reconstructing audio with SAE with n_latent=${n_latent} and k=${k}, using codec ${codec_name} on CUDA device ${cuda_idx}"

    python -m utils.plot_female_probability_by_alpha \
      --result-dir exp/voxprofile_accent/${codec_name}_nlatent${n_latent}_k${k}/reconstruct_audio_age/age_classification

done