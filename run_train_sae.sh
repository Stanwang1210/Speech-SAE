data_dir=data/voxprofile_other
exp_dir=exp/voxprofile_accent_other
cuda_idx=1

for codec_name in "mimi" "dac_24k" "speech_tokenizer_16k" "encodec_24k_6bps" "encodec_24k_12bps" "encodec_24k_1_5bps"; do 
# for codec_name in "encodec_24k_1_5bps"; do 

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

    # n_latents=($((d_model * 10)) )
    n_latents=($((d_model * 2)) $((d_model * 5)) $((d_model * 10)) $((d_model * 20)))
    for n_latent in "${n_latents[@]}"; do

        k_list=($((d_model / 2)) $((d_model / 4)) $((d_model / 10)) $((d_model / 20)))
        for k in "${k_list[@]}"; do

            act_dir="${exp_dir}/${codec_name}_nlatent${n_latent}_k${k}/activations/test"
            if [ -d "${act_dir}" ]; then
                echo "Skipping existing run: ${act_dir}"
                continue
            fi
            echo "Training SAE with n_latent=${n_latent} and k=${k}, using codec ${codec_name} on CUDA device ${cuda_idx}"
            CUDA_VISIBLE_DEVICES=${cuda_idx} python -m src.train \
                --data_dir ${data_dir} \
                --codec_name ${codec_name} \
                --exp_dir ${exp_dir} \
                --n_latent ${n_latent} \
                --k ${k} \
                --train_config configs/train_sae_voxprofile.yaml 
        done
        # echo "Waiting all jobs for codec ${codec_name}, n_latent ${n_latent}, to finish..."
        # wait
    done
    echo "All jobs for codec ${codec_name} finished."

done