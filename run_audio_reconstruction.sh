#!/usr/bin/env bash
set -euo pipefail

attribute="${ATTRIBUTE:-accent}"
data_dir="${DATA_DIR:-data/voxprofile}"
exp_dir="${EXP_DIR:-exp/voxprofile_accent}"
feature_dir="${FEATURE_DIR:-codec_temporal_code}"
batch_size="${BATCH_SIZE:-256}"
python_bin="${PYTHON_BIN:-python}"
read -r -a codecs <<< "${CODECS:-mimi speech_tokenizer_16k encodec_24k_6bps}"
read -r -a taus <<< "${TAUS:-100.0}"
read -r -a alphas <<< "${ALPHAS:-1.0 2.0 5.0 10.0 20.0 50.0 100.0 200.0}"
IFS=',' read -r -a gpu_ids <<< "${CUDA_IDX:-0,1}"

codec_dimension() {
    case "$1" in
        encodec_24k_6bps|encodec_24k_12bps|encodec_24k_1_5bps) echo 128 ;;
        mimi) echo 512 ;;
        speech_tokenizer_16k|dac_24k) echo 1024 ;;
        *) echo "Unsupported codec: $1" >&2; return 1 ;;
    esac
}

if (( ${#codecs[@]} == 0 || ${#taus[@]} == 0 || ${#gpu_ids[@]} == 0 )); then
    echo "CODECS, TAUS, and CUDA_IDX must not be empty." >&2
    exit 2
fi

gpu_count=${#gpu_ids[@]}
job_pids=()

wait_jobs() {
    local pid failed=0
    for pid in "${job_pids[@]}"; do
        if ! wait "${pid}"; then
            failed=1
        fi
    done
    job_pids=()
    (( failed == 0 ))
}

# Shared reconstruction phase: no attribute or tau filtering.
job_index=0
for codec_name in "${codecs[@]}"; do
    d_model=$(codec_dimension "${codec_name}")
    n_latent=$((d_model * 10))
    k=$((d_model / 10))
    sae_dir="${exp_dir}/${codec_name}_nlatent${n_latent}_k${k}"
    gpu_id="${gpu_ids[job_index % gpu_count]}"

    echo "[GPU ${gpu_id}] ${codec_name}: shared baselines -> reconstruct_audio"
    CUDA_VISIBLE_DEVICES="${gpu_id}" "${python_bin}" -m src.inference \
        --data_dir "${data_dir}" \
        --split test \
        --feature_dir "${feature_dir}" \
        --codec_name "${codec_name}" \
        --sae_dir "${sae_dir}" \
        --output_dir reconstruct_audio \
        --batch_size "${batch_size}" \
        --reconstruct &
    job_pids+=("$!")
    ((job_index += 1))
done
wait_jobs

# Steering phase: one independent directory per attribute and tau.
job_index=1
for codec_name in "${codecs[@]}"; do
    d_model=$(codec_dimension "${codec_name}")
    n_latent=$((d_model * 10))
    k=$((d_model / 10))
    sae_dir="${exp_dir}/${codec_name}_nlatent${n_latent}_k${k}"

    for tau_coeff in "${taus[@]}"; do
        gpu_id="${gpu_ids[job_index % gpu_count]}"
        output_dir="reconstruct_audio_${attribute}_${tau_coeff}"

        echo "[GPU ${gpu_id}] ${codec_name}: steering -> ${output_dir}"
        CUDA_VISIBLE_DEVICES="${gpu_id}" "${python_bin}" -m src.inference \
            --data_dir "${data_dir}" \
            --split test \
            --feature_dir "${feature_dir}" \
            --codec_name "${codec_name}" \
            --sae_dir "${sae_dir}" \
            --attribute "${attribute}" \
            --attribute-features "${sae_dir}/${attribute}_${tau_coeff}_features.json" \
            --label-file "${data_dir}/test/attr_${attribute}" \
            --output_dir "${output_dir}" \
            --alpha_list "${alphas[@]}" \
            --batch_size "${batch_size}" \
            --run-steer &
        job_pids+=("$!")
        ((job_index += 1))
    done
done

wait_jobs
