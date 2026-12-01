"""Real Qwen2-VL inference only. No substitute model or expert fallback."""
class QwenPolicy:
    def __init__(self, checkpoint, modality="vtla"):
        import torch
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            checkpoint, torch_dtype=torch.bfloat16, device_map="auto")
        if self.model.config.model_type != "qwen2_vl":
            raise ValueError("VTLA requires Qwen2-VL")
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(checkpoint)
        self.modality = modality

    def generate(self, observation, temperature=None):
        import torch
        from qwen_vl_utils import process_vision_info
        from .vgte import messages
        # Observation is a restricted sensor-only dataclass, never an env object.
        message = messages(observation.instruction, observation.shape, observation.left,
                           observation.right, observation.wrist, self.modality)
        text = self.processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        images, videos = process_vision_info(message)
        inputs = self.processor(text=[text], images=images, videos=videos, padding=True, return_tensors="pt").to(self.model.device)
        options = {"max_new_tokens": 64, "do_sample": temperature is not None}
        if temperature is not None:
            options["temperature"] = temperature
        with torch.inference_mode():
            tokens = self.model.generate(**inputs, **options)
        return self.processor.batch_decode(tokens[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
