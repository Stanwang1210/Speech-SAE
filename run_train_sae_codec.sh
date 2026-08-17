data_dir=data/voxprofile
exp_dir=exp/voxprofile_accent
feature_dir=codec_temporal_code
cuda_idx=0

# for codec_name in "mimi" "dac_24k" "speech_tokenizer_16k" "encodec_24k_6bps" ; do 
for codec_name in "mimi" "speech_tokenizer_16k" "encodec_24k_6bps"; do 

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


    act_dir="${exp_dir}/${codec_name}_nlatent${n_latent}_k${k}/activations/test"
    # if [ -d "${act_dir}" ]; then
    #     echo "Skipping existing run: ${act_dir}"
    #     continue
    # fi
    echo "Training SAE with n_latent=${n_latent} and k=${k}, using codec ${codec_name} on CUDA device ${cuda_idx}"
    CUDA_VISIBLE_DEVICES=${cuda_idx} python -m src.train \
        --data_dir ${data_dir} \
        --feature_dir ${feature_dir} \
        --codec_name ${codec_name} \
        --exp_dir ${exp_dir} \
        --n_latent ${n_latent} \
        --k ${k} \
        --discrete_input \
        --train_config temporal_config/train_sae_voxprofile.yaml &

    cuda_idx=$(( (cuda_idx + 1) % 4 ))  # Cycle through CUDA devices 0-3

done