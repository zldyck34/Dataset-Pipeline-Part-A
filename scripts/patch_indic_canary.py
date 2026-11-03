import shutil
from pathlib import Path

def patch_file(p: Path):
    if not p.exists():
        print(f"Skipping {p}, does not exist")
        return
    text = p.read_text(encoding="utf-8")
    
    # 1. Add can_generate if not present
    if "def can_generate" not in text:
        target = "class IndicCanaryForConditionalGeneration(PreTrainedModel, GenerationMixin):"
        replacement = target + "\n    @classmethod\n    def can_generate(cls) -> bool:\n        return True\n"
        if target in text:
            text = text.replace(target, replacement, 1)
            print(f"Added can_generate to {p}")
        else:
            print(f"Could not find target class in {p}")
    else:
        print(f"can_generate already present in {p}")

    # 2. Add prepare_inputs_for_generation if not present
    if "def prepare_inputs_for_generation" not in text:
        prep_code = '''
    def prepare_inputs_for_generation(
        self,
        decoder_input_ids,
        past_key_values=None,
        attention_mask=None,
        encoder_outputs=None,
        **kwargs,
    ):
        if past_key_values is not None:
            if hasattr(past_key_values, "self_attention_cache"):
                past_length = past_key_values.self_attention_cache.get_seq_length()
            else:
                past_length = past_key_values[0][0].shape[2]
            if decoder_input_ids.shape[1] > past_length:
                decoder_input_ids = decoder_input_ids[:, past_length:]

        return {
            "encoder_outputs": encoder_outputs,
            "past_key_values": past_key_values,
            "decoder_input_ids": decoder_input_ids,
            "attention_mask": attention_mask,
            "use_cache": kwargs.get("use_cache", True),
        }
'''
        text = text + prep_code
        print(f"Added prepare_inputs_for_generation to {p}")
    else:
        print(f"prepare_inputs_for_generation already present in {p}")

    # 3. Add GenerationConfig check in __init__ if missing
    if "GenerationConfig.from_model_config" not in text:
        target = "self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=True)"
        replacement = target + """
        try:
            from transformers import GenerationConfig
            self.generation_config = GenerationConfig.from_model_config(config)
        except Exception:
            pass"""
        if target in text:
            text = text.replace(target, replacement, 1)
            print(f"Added generation_config to {p}")

    p.write_text(text, encoding="utf-8")
    print(f"Saved {p}")

# Paths to patch
local_p = Path("models/indic-transcribe-core/modeling_indic_canary.py")
patch_file(local_p)

# HF cache path
cache_dir = Path.home() / ".cache" / "huggingface" / "hub" / "models--bodhan-ai--indic-transcribe-core" / "snapshots"
if cache_dir.exists():
    for snap in cache_dir.iterdir():
        if snap.is_dir():
            snap_p = snap / "modeling_indic_canary.py"
            patch_file(snap_p)
            # Also copy patched indic_transcribe.py
            local_it = Path("models/indic-transcribe-core/indic_transcribe.py")
            snap_it = snap / "indic_transcribe.py"
            if local_it.exists() and snap_it.exists():
                shutil.copy2(local_it, snap_it)
                print(f"Copied {local_it} to {snap_it}")
