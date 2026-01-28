import whisper

class STTEngine:
    def __init__(self, model_size="base"):
        print(f"Loading Whisper model ('{model_size}')...")
        self.model = whisper.load_model(model_size)

    def transcribe(self, audio_path):
        """
        Transcribes audio file to text.
        """
        print(f"Transcribing {audio_path}...")
        # fp16=False suppresses the warning on CPUs
        result = self.model.transcribe(audio_path, fp16=False)
        return result['text']
