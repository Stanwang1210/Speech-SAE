#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 || $# > 2 )); then
    echo "Usage: $0 {gender|age|accent} [all|baselines|steer]" >&2
    exit 2
fi

attribute=$1
mode=${2:-all}
if [[ "${mode}" != "all" && "${mode}" != "baselines" && "${mode}" != "steer" ]]; then
    echo "Mode must be all, baselines, or steer." >&2
    exit 2
fi

exp_dir="${EXP_DIR:-exp/voxprofile_accent}"
python_bin="${PYTHON_BIN:-python}"
batch_size="${BATCH_SIZE:-16}"
read -r -a codecs <<< "${CODECS:-mimi speech_tokenizer_16k encodec_24k_6bps}"
read -r -a taus <<< "${TAUS:-100.0}"
read -r -a alphas <<< "${ALPHAS:-1.0 2.0 5.0 10.0 20.0 50.0 100.0 200.0}"
IFS=',' read -r -a gpu_ids <<< "${CUDA_IDX:-0,1}"

cudnn_lib=/data2/shihheng/miniconda3/envs/sae/lib/python3.10/site-packages/nvidia/cudnn/lib
export LD_LIBRARY_PATH="${cudnn_lib}:${LD_LIBRARY_PATH:-}"

case "${attribute}" in
    gender) source=female; target=male ;;
    age) source=young; target=senior ;;
    accent) source=US; target=UK ;;
    *) echo "Unknown attribute: ${attribute}" >&2; exit 2 ;;
esac

codec_dimension() {
    case "$1" in
        encodec_24k_6bps|encodec_24k_12bps|encodec_24k_1_5bps) echo 128 ;;
        mimi) echo 512 ;;
        speech_tokenizer_16k|dac_24k) echo 1024 ;;
        *) echo "Unsupported codec: $1" >&2; return 1 ;;
    esac
}

model_dir() {
    local codec_name=$1
    local d_model n_latent k
    d_model=$(codec_dimension "${codec_name}")
    n_latent=$((d_model * 10))
    k=$((d_model / 10))
    echo "${exp_dir}/${codec_name}_nlatent${n_latent}_k${k}"
}

if (( ${#codecs[@]} == 0 || ${#taus[@]} == 0 || ${#alphas[@]} == 0 || ${#gpu_ids[@]} == 0 )); then
    echo "CODECS, TAUS, ALPHAS, and CUDA_IDX must not be empty." >&2
    exit 2
fi

# Avoid concurrent creation of the dynamic ONNX model.
if [[ "${attribute}" != "accent" ]]; then
    "${python_bin}" -c \
        "from src.attr_classification import prepare_gender_age_batch_model; prepare_gender_age_batch_model()"
fi

run_baseline_worker() {
    local worker_index=$1
    local gpu_id=$2
    local index=0
    local codec_name root baseline_dir steering_dir
    local tau_coeff="${taus[0]}"
    local alpha="${alphas[0]}"

    for codec_name in "${codecs[@]}"; do
        if (( index % worker_count == worker_index )); then
            root=$(model_dir "${codec_name}")
            baseline_dir="${root}/reconstruct_audio"
            steering_dir="${root}/reconstruct_audio_${attribute}_${tau_coeff}"
            echo "[GPU ${gpu_id}] baselines: ${codec_name} -> ${baseline_dir}"
            CUDA_VISIBLE_DEVICES="${gpu_id}" "${python_bin}" -m src.attr_classification \
                --mode baselines-only \
                --original-wav-scp "${baseline_dir}/original/wav.scp" \
                --codec-wav-scp "${baseline_dir}/codec/wav.scp" \
                --sae-wav-scp "${baseline_dir}/sae/wav.scp" \
                --source-to-target-wav-scp "${steering_dir}/${source}_to_${target}/alpha_${alpha}/wav.scp" \
                --target-to-source-wav-scp "${steering_dir}/${target}_to_${source}/alpha_${alpha}/wav.scp" \
                --output-dir "${baseline_dir}/${attribute}_classification" \
                --batch-size "${batch_size}" \
                --sample-stride 1 \
                --measure "${attribute}"
        fi
        ((index += 1))
    done
}

run_steer_worker() {
    local worker_index=$1
    local gpu_id=$2
    local index=0
    local codec_name tau_coeff alpha root baseline_dir steering_dir

    for codec_name in "${codecs[@]}"; do
        root=$(model_dir "${codec_name}")
        baseline_dir="${root}/reconstruct_audio"
        for tau_coeff in "${taus[@]}"; do
            steering_dir="${root}/reconstruct_audio_${attribute}_${tau_coeff}"
            for alpha in "${alphas[@]}"; do
                if (( index % worker_count == worker_index )); then
                    echo "[GPU ${gpu_id}] steer: ${codec_name}, tau=${tau_coeff}, alpha=${alpha}"
                    CUDA_VISIBLE_DEVICES="${gpu_id}" "${python_bin}" -m src.attr_classification \
                        --mode steer-only \
                        --baseline-score-scp "${baseline_dir}/${attribute}_classification/${attribute}.scp" \
                        --source-to-target-wav-scp "${steering_dir}/${source}_to_${target}/alpha_${alpha}/wav.scp" \
                        --target-to-source-wav-scp "${steering_dir}/${target}_to_${source}/alpha_${alpha}/wav.scp" \
                        --output-dir "${steering_dir}/${attribute}_classification/alpha_${alpha}" \
                        --batch-size "${batch_size}" \
                        --measure "${attribute}"
                fi
                ((index += 1))
            done
        done
    done
}

run_phase() {
    local function_name=$1
    local total_jobs=$2
    local pid failed=0
    local -a pids=()

    worker_count=${#gpu_ids[@]}
    if (( worker_count > total_jobs )); then
        worker_count=${total_jobs}
    fi
    for ((worker_index = 0; worker_index < worker_count; worker_index += 1)); do
        "${function_name}" "${worker_index}" "${gpu_ids[worker_index]}" &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do
        if ! wait "${pid}"; then
            failed=1
        fi
    done
    (( failed == 0 ))
}

if [[ "${mode}" == "all" || "${mode}" == "baselines" ]]; then
    run_phase run_baseline_worker "${#codecs[@]}"
fi

if [[ "${mode}" == "all" || "${mode}" == "steer" ]]; then
    run_phase run_steer_worker "$((${#codecs[@]} * ${#taus[@]} * ${#alphas[@]}))"

    classification_dirs=()
    for codec_name in "${codecs[@]}"; do
        root=$(model_dir "${codec_name}")
        for tau_coeff in "${taus[@]}"; do
            classification_dirs+=(
                "${root}/reconstruct_audio_${attribute}_${tau_coeff}/${attribute}_classification"
            )
        done
    done
    "${python_bin}" -m utils.plot_female_probability_by_alpha \
        --result-dir "${classification_dirs[@]}" \
        --attribute "${attribute}" \
        --output "${exp_dir}/${attribute}_by_alpha.png"
fi
