#!/usr/bin/env bash

set -Eeuo pipefail

# Run every extractor in its own process group. A normal TERM/INT/HUP sent to
# this launcher is then forwarded to the complete group (including DataLoader
# workers), rather than leaving GPU-owning Python processes behind.
extractor_pids=()

cleanup_extractors() {
    local exit_status=$?
    local pid
    local deadline
    local any_alive

    trap - EXIT INT TERM HUP

    for pid in "${extractor_pids[@]}"; do
        kill -TERM -- "-${pid}" 2>/dev/null || true
    done

    # Give Python a short opportunity to unwind, then force only the process
    # groups created by this script to exit.
    deadline=$((SECONDS + 10))
    while (( SECONDS < deadline )); do
        any_alive=0
        for pid in "${extractor_pids[@]}"; do
            if kill -0 -- "-${pid}" 2>/dev/null; then
                any_alive=1
                break
            fi
        done
        (( any_alive == 0 )) && break
        sleep 0.2
    done

    for pid in "${extractor_pids[@]}"; do
        kill -KILL -- "-${pid}" 2>/dev/null || true
    done
    wait 2>/dev/null || true

    exit "${exit_status}"
}

trap cleanup_extractors EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

start_extractor() {
    local gpu_id=$1
    shift
    setsid env CUDA_VISIBLE_DEVICES="${gpu_id}" \
        python -m data_utils.code_extracter "$@" &
    extractor_pids+=("$!")
}

# python -m data_utils.preprocess \
#     --data_config temporal_config/data_config_voxprofile.yaml 



# Extract Dac data

total_split=8
data_root_dir=data/voxprofile
feature_dir=codec_temporal_code 

python data_utils/split_dac_wav.py ${total_split} ${data_root_dir}

start_extractor 3 \
    --data_config temporal_config/extract_code_voxprofile.yaml

for split_index in $(seq 0 3); do
    start_extractor 1 \
        --data_config temporal_config/extract_code_voxprofile_dac.yaml \
        --split_index ${split_index} \
        --multiprocess
done
for split_index in $(seq 4 7); do
    start_extractor 2 \
        --data_config temporal_config/extract_code_voxprofile_dac.yaml \
        --split_index ${split_index} \
        --multiprocess
done

for _ in "${extractor_pids[@]}"; do
    wait -n
done

# All extractor groups have been reaped. Avoid signalling a recycled PID from
# the EXIT trap during the non-GPU post-processing below.
extractor_pids=()


python data_utils/combine_dac_wav.py ${total_split} ${data_root_dir} ${feature_dir}

for codec_name in "mimi" "dac_24k" "speech_tokenizer_16k" "encodec_24k_6bps" ; do
    # python data_utils/split_logistic_train.py ${codec_name} ${data_root_dir} ${feature_dir}
    python data_utils/pack_data.py ${codec_name} ${data_root_dir} ${feature_dir}
done
