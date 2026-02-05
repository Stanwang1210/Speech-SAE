data_dir=data/voxprofile
exp_dir=exp/voxprofile_accent

codec_name=encodec_24k_6bps

if [ ${codec_name} == "encodec_24k_6bps" ]; then
    d_model=128
else
    echo "Unsupported codec_name: ${codec_name}"
    exit 1
fi

n_latents=($((d_model * 2)) $((d_model * 5)) $((d_model * 10)) $((d_model * 20)))
cuda_idx=0

for n_latent in "${n_latents[@]}"; do
    k_list=(10 20 50 100 200 500)
    # k_list=(10)

    for k in "${k_list[@]}"; do
        if [ $k -gt $((n_latent / 2)) ]; then
            echo "Skipping k=${k} since it cannot be greater than n_latent/2=$((n_latent / 2))"
            continue
        fi
        echo "Training SAE with n_latent=${n_latent} and k=${k}"
        CUDA_VISIBLE_DEVICES=${cuda_idx} python -m src.train \
            --data_dir ${data_dir} \
            --codec_name ${codec_name} \
            --exp_dir ${exp_dir} \
            --n_latent ${n_latent} \
            --k ${k} \
            --train_config configs/train_sae_voxprofile.yaml &
    done
    cuda_idx=$((1 - cuda_idx))
    echo "Switching to CUDA device ${cuda_idx}"
    if [[ ${cuda_idx} -eq 0 ]]; then
        wait
    fi
done