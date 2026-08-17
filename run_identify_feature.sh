
data_dir=data/voxprofile
exp_dir=exp/voxprofile_accent
feature_dir=codec_temporal_code
cuda_idx=0
top_n=100
attribute=accent

# for codec_name in "mimi" "dac_24k" "speech_tokenizer_16k" "encodec_24k_6bps" ; do 
for tau_coeff in 100.0; do
    for codec_name in "speech_tokenizer_16k" "encodec_24k_6bps" ; do 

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
        sae_dir=${exp_dir}/${codec_name}_nlatent${n_latent}_k${k}

        python -m src.identify_feature \
        --exp_dir ${sae_dir} \
        --attribute ${attribute} \
        --label-file data/voxprofile/test/attr_${attribute} \
        --top-n 100 \
        --tau_coeff ${tau_coeff} \
        --output ${sae_dir}/${attribute}_${tau_coeff}_features.json &

    done
done
wait
