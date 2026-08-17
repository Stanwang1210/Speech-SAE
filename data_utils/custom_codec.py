from transformers import MimiModel, AutoFeatureExtractor
from SoundCodec.base_codec.general import BatchExtractedUnit
def load_custom_codec(codec_name):
    if codec_name == "mimi":
        return MimiCodecWrapper()
    else:
        raise ValueError(f"Unknown codec: {codec_name}")
    
    
class MimiCodecWrapper:
    def __init__(self):
        self.model = MimiModel.from_pretrained("kyutai/mimi").cuda()
        self.feature_extractor = AutoFeatureExtractor.from_pretrained("kyutai/mimi")
        self.model.sample_rate = self.model.config.sampling_rate
        self.model.frame_rate = self.model.config._frame_rate
        self.model.d_model = self.model.config.hidden_size
        
    def batch_extract_unit(self, data_list):
        raw_audio_list = [data["audio"]["array"] for data in data_list]
        inputs = self.feature_extractor(raw_audio=raw_audio_list, sampling_rate=self.feature_extractor.sampling_rate, return_tensors="pt")
        inputs['input_values'] = inputs['input_values'].cuda()
        encoder_outputs = self.model.encode(**inputs)
        
        batch_extracted_unit = BatchExtractedUnit(
            units = [encoder_output for encoder_output in encoder_outputs['audio_codes']],
            stuff_for_synth = [],
            batch_size = len(data_list)
        )
        return batch_extracted_unit
