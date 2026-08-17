data_dir=data/voxprofile
exp_dir=exp/voxprofile_accent
feature_dir=codec_temporal_code
cuda_idx="2"


# for codec_name in "mimi" "dac_24k" "speech_tokenizer_16k" "encodec_24k_6bps" ; do 
for codec_name in "speech_tokenizer_16k"; do 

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

    reconstruct_dir="${exp_dir}/${codec_name}_nlatent${n_latent}_k${k}/reconstruct_audio"
    if [ ! -d "${reconstruct_dir}" ]; then
        echo "Reconstruction not found: ${reconstruct_dir}"
        continue
    fi
    SAE_PRED_WAVSCP=../${reconstruct_dir}/sae/wav.scp
    CODEC_PRED_WAVSCP=../${reconstruct_dir}/codec/wav.scp
    GT_WAVSCP=../${reconstruct_dir}/original/wav.scp
    SCORE_DIR=../${reconstruct_dir}/versa_scores
    SPLIT_SIZE=16

    cd versa
    # rm -rf ${SCORE_DIR}

    # Run the scoring script for SAE predictions
    CUDA_VISIBLE_DEVICES=${cuda_idx} bash launch_local.sh \
        ${SAE_PRED_WAVSCP} ${GT_WAVSCP} ${SCORE_DIR}/sae ${SPLIT_SIZE} \
        --text="../${reconstruct_dir}/original/text" 

    
    # CUDA_VISIBLE_DEVICES=${cuda_idx}  bash launch_local.sh \
    #     ${CODEC_PRED_WAVSCP} ${GT_WAVSCP} ${SCORE_DIR}/codec ${SPLIT_SIZE} \
    #     --text="../${reconstruct_dir}/original/text" 
    
    CUDA_VISIBLE_DEVICES=${cuda_idx} bash launch_local.sh \
        ${GT_WAVSCP} ${GT_WAVSCP} ${SCORE_DIR}/original ${SPLIT_SIZE} \
        --text="../${reconstruct_dir}/original/text" 
    


done

