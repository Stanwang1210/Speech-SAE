
class CodecDimension:
    def __init__(self):
        
        self.d_model = {
            "encodec_24k_6bps": 128,
            "encodec_24k_12bps": 128,
            "encodec_24k_1_5bps": 128,
            "mimi": 512,
            "speech_tokenizer_16k": 1024,
            "dac_24k": 1024
        }

    def get_d_model(self, codec_name):
        if codec_name in self.d_model:
            return self.d_model[codec_name]
        else:
            raise ValueError(f"Unsupported codec name: {codec_name}")