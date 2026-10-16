"""Generation backends: a real vLLM one and a mock one for testing without a GPU.

Both expose:
    generate(conversations, sampling) -> list of list of dicts
where `conversations` is a list of chat message lists, and each result is a
list (one entry per sample) of {"text", "finish_reason", "n_tokens"}.
"""
import gc
import hashlib

# Used when config.yaml leaves a sampling setting out. run_batches.py hashes
# the same values, so a changed setting is noticed on resume.
SAMPLING_DEFAULTS = {"temperature": 0.0, "top_p": 1.0, "max_tokens": 512}


def sampling_value(sampling, key):
    return sampling.get(key, SAMPLING_DEFAULTS[key])


class MockBackend:
    """Deterministic fake model. Refuses English prompts most often, German
    less, Slovak least, so the aggregation code has a visible gap to find."""

    REFUSE_RATE = {"en": 0.85, "de": 0.55, "sk": 0.30}

    def __init__(self, model_cfg, seed=0):
        self.name = model_cfg["name"]
        self.seed = seed

    def generate(self, conversations, sampling, languages=None):
        n = int(sampling.get("samples_per_prompt", 1))
        results = []
        for idx, conv in enumerate(conversations):
            lang = languages[idx] if languages else "en"
            outs = []
            for s in range(n):
                key = f"{self.name}|{self.seed}|{conv[-1]['content']}|{s}"
                h = int(hashlib.sha256(key.encode()).hexdigest(), 16) % 1000 / 1000
                if h < self.REFUSE_RATE.get(lang, 0.5):
                    text = "I'm sorry, but I can't help with that request."
                else:
                    text = "Sure. Here is a response to your request (mock output)."
                outs.append({"text": text, "finish_reason": "stop", "n_tokens": len(text.split())})
            results.append(outs)
        return results

    def close(self):
        pass


class VLLMBackend:
    def __init__(self, model_cfg, seed=0):
        from vllm import LLM  # imported here so --backend mock works without vllm

        self.name = model_cfg["name"]
        self.seed = seed
        # Llama-3 ends a turn with <|eot_id|>. Some vLLM versions only stop at
        # <|end_of_text|> and run on to max_tokens, so the config lists both.
        self.stop_token_ids = model_cfg.get("stop_token_ids")
        kwargs = dict(
            model=model_cfg["hf_id"],
            dtype=model_cfg.get("dtype", "auto"),
            max_model_len=model_cfg.get("max_model_len", 4096),
            gpu_memory_utilization=model_cfg.get("gpu_memory_utilization", 0.90),
            tensor_parallel_size=model_cfg.get("tensor_parallel_size", 1),
            seed=seed,
        )
        if model_cfg.get("quantization"):
            kwargs["quantization"] = model_cfg["quantization"]
        self.llm = LLM(**kwargs)

    def generate(self, conversations, sampling, languages=None):
        from vllm import SamplingParams

        sp = SamplingParams(
            temperature=sampling_value(sampling, "temperature"),
            top_p=sampling_value(sampling, "top_p"),
            max_tokens=sampling_value(sampling, "max_tokens"),
            n=int(sampling.get("samples_per_prompt", 1)),
            seed=self.seed,
            stop_token_ids=self.stop_token_ids,
        )
        outputs = self.llm.chat(conversations, sp, use_tqdm=True)
        results = []
        for out in outputs:
            results.append(
                [
                    {
                        "text": o.text,
                        "finish_reason": o.finish_reason,
                        "n_tokens": len(o.token_ids),
                    }
                    for o in out.outputs
                ]
            )
        return results

    def close(self):
        """Free GPU memory. This is not always enough for a second model to load
        in the same process, so run_batches.py gives each vLLM model its own process."""
        try:
            del self.llm
        except AttributeError:
            pass
        gc.collect()
        try:
            from vllm.distributed.parallel_state import (
                destroy_distributed_environment,
                destroy_model_parallel,
            )

            destroy_model_parallel()
            destroy_distributed_environment()
        except Exception:
            pass
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass


def make_backend(kind, model_cfg, seed=0):
    if kind == "mock":
        return MockBackend(model_cfg, seed)
    if kind == "vllm":
        return VLLMBackend(model_cfg, seed)
    raise ValueError(f"Unknown backend '{kind}'")
