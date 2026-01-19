import torch


def load_feature_from_unit(codec_name, codec_model, codes):
    if codec_name.startswith("encodec"):
        return encodec_load_feature_from_unit(codec_model, codes)
    else:
        raise NotImplementedError(
            f"load_feature_from_unit not implemented for codec: {codec_name}"
        )


@torch.no_grad()
def encodec_load_feature_from_unit(codec_model, codes):
    """Load features from extracted unit using the codec model."""

    codes = codes.transpose(0, 1)
    feature = codec_model.model.quantizer.decode(codes).transpose(1, 2)
    return feature  # [B, T, D]
