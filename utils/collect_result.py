import os
import pandas as pd
import sys
import numpy as np
from utils.codec_dimension import CodecDimension

expdirs = ['exp/voxprofile_accent', 'exp/voxprofile_accent_other']
codec_names = ["encodec_24k_1_5bps", "encodec_24k_6bps", "encodec_24k_12bps", "dac_24k", "mimi", "speech_tokenizer_16k"]
for expdir in expdirs:
    if expdir.endswith("_other"):
        output_total_csv = os.path.join(expdir, "other_logistic_regression_all_codecs_metrics_summary_by5.csv")
    else:
        output_total_csv = os.path.join(expdir, "logistic_regression_all_codecs_metrics_summary_by5.csv")

    total_rows = []

    for codec_name in codec_names:
        d_model = CodecDimension().get_d_model(codec_name)
        k_list = [d_model // 2, d_model // 4, d_model // 10, d_model // 20]
        n_latents_list = [d_model * 2, d_model * 5, d_model * 10, d_model * 20]
        output_csv_path = os.path.join(expdir, f"logistic_regression_{codec_name}_metrics_summary.csv")

        rows = []
        for n_latent in n_latents_list:
            for k in k_list:
                csv_file = os.path.join(
                    expdir,
                    f"{codec_name}_nlatent{n_latent}_k{k}/logistic_regression_metrics.csv"
                )

                if not os.path.exists(csv_file):
                    print(f"Warning: Missing file {csv_file}", file=sys.stderr)
                    continue

                with open(csv_file, "r") as f:
                    lines = f.readlines()
                    mean = [x.strip() for x in lines[-2].strip().split(",")]
                    std = [x.strip() for x in lines[-1].strip().split(",")]
                    acc, f1, precision, recall = map(float, mean[1:])
                    acc_std, f1_std, precision_std, recall_std = map(float, std[1:])

                row = {
                    "codec": codec_name,
                    "D_z / D_d": n_latent // d_model,
                    "sparsity (%)": np.ceil(k*100 / d_model),
                    "acc (%)": f'{acc*100:.2f} ± {acc_std*100:.2f}',
                    "f1 (%)": f'{f1*100:.2f} ± {f1_std*100:.2f}',
                    "precision (%)": f'{precision*100:.2f} ± {precision_std*100:.2f}',
                    "recall (%)": f'{recall*100:.2f} ± {recall_std*100:.2f}',
                }
                rows.append(row)
                total_rows.append(row)
        reference_csv_file = os.path.join(expdir, f"{codec_name}_reference/logistic_regression_metrics.csv")
        if not os.path.exists(reference_csv_file):
            print(f"Warning: Missing file {reference_csv_file}", file=sys.stderr)
            continue

        with open(reference_csv_file, "r") as f:
            lines = f.readlines()
            mean = [x.strip() for x in lines[-2].strip().split(",")]
            std = [x.strip() for x in lines[-1].strip().split(",")]
            acc, f1, precision, recall = map(float, mean[1:])
            acc_std, f1_std, precision_std, recall_std = map(float, std[1:])
            row = {
                "codec": codec_name,
                "D_z / D_d": 1,
                "sparsity (%)": 'reference',
                "acc (%)": f'{acc*100:.2f} ± {acc_std*100:.2f}',
                "f1 (%)": f'{f1*100:.2f} ± {f1_std*100:.2f}',
                "precision (%)": f'{precision*100:.2f} ± {precision_std*100:.2f}',
                "recall (%)": f'{recall*100:.2f} ± {recall_std*100:.2f}',
            }
        rows.append(row)
        total_rows.append(row)
        
        df = pd.DataFrame(rows, columns=["codec", "D_z / D_d", "sparsity (%)", "acc (%)", "f1 (%)", "precision (%)", "recall (%)"])
        if not df.empty:
            df = df.sort_values(by=["D_z / D_d", "sparsity (%)"], ascending=[True, True]).reset_index(drop=True)
        df.to_csv(output_csv_path, index=False, encoding='utf-8-sig')
        print(f"Saved: {output_csv_path} (rows={len(df)})")

    total_df = pd.DataFrame(total_rows, columns=["codec", "D_z / D_d", "sparsity (%)", "acc (%)", "f1 (%)", "precision (%)", "recall (%)"])
    if not total_df.empty:
        total_df["codec"] = pd.Categorical(
            total_df["codec"],
            categories=codec_names,
            ordered=True
        )
        total_df = total_df.sort_values(
            by=["codec", "D_z / D_d", "sparsity (%)"],
            ascending=[True, True, True]
        ).reset_index(drop=True)

    total_df.to_csv(output_total_csv, index=False, encoding='utf-8-sig')
    print(f"Saved total summary: {output_total_csv} (rows={len(total_df)})")