"""Small LLM inference and strict decoding of the two-label JSON response."""

from __future__ import annotations

import json
from itertools import product

from pydantic import BaseModel, ConfigDict

from src.schemas.result import Category, Priority, make_decision


class GeneratedLabels(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    category: Category
    priority: Priority


def reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def decode_labels(response):
    value = json.loads(response, object_pairs_hook=reject_duplicate_keys)
    return GeneratedLabels.model_validate(value)


def json_prefix_tokens(tokenizer, taxonomy, eos, max_tokens):
    categories = [*taxonomy["categories"], taxonomy["unknown_category"]]
    priorities = [*taxonomy["priorities"], taxonomy["unknown_priority"]]
    allowed = {}
    for category, priority in product(categories, priorities):
        encoded = tokenizer.encode(json.dumps({"category": category, "priority": priority}, separators=(",", ":")), add_special_tokens=False)
        if len(encoded) + 1 > max_tokens:
            raise ValueError("The generated JSON grammar exceeds max_new_tokens")
        for index, token in enumerate([*encoded, eos]):
            allowed.setdefault(tuple(encoded[:index]), set()).add(token)
    return {prefix: sorted(tokens) for prefix, tokens in allowed.items()}


class ContextLimit(ValueError):
    """The ticket plus the complete prompt does not fit the inference budget."""


def execution_profile(config, device="auto"):
    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was selected but PyTorch cannot access a GPU")
        return "cuda", "cuda_nf4_fp16"
    quantization = getattr(torch.ao, "quantization", None)
    if (config["cpu"]["quantization"] == "dynamic_int8" and hasattr(quantization, "quantize_dynamic")
            and "fbgemm" in torch.backends.quantized.supported_engines):
        return "cpu", "cpu_dynamic_int8"
    return "cpu", "cpu_fp32"


class TransformersGeneration:
    def __init__(self, config, taxonomy, device="auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig

        device, self.mode = execution_profile(config, device)
        common = {"revision": config["revision"], "token": False, "trust_remote_code": config["trust_remote_code"]}
        self.tokenizer = AutoTokenizer.from_pretrained(config["repository"], **common)
        mode = config["gpu"] if device == "cuda" else config["cpu"]
        options = {"use_safetensors": config["use_safetensors"], "dtype": getattr(torch, mode["dtype"])}
        if device == "cuda":
            quantization = dict(mode["quantization"])
            quantization["bnb_4bit_compute_dtype"] = getattr(torch, quantization["bnb_4bit_compute_dtype"])
            options.update(quantization_config=BitsAndBytesConfig(**quantization), device_map={"": 0})
        self.model = AutoModelForCausalLM.from_pretrained(config["repository"], **common, **options).eval()
        if device == "cuda" and (not self.model.is_loaded_in_4bit or self.model.device.type != "cuda"):
            raise RuntimeError("The GPU model did not load with the configured 4-bit quantization")

        if self.mode == "cpu_dynamic_int8":
            torch.backends.quantized.engine = "fbgemm"
            self.model = torch.ao.quantization.quantize_dynamic(self.model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)

        generation = config["generation"]
        self.generation_config = GenerationConfig(
            do_sample=generation["do_sample"], num_beams=generation["num_beams"],
            repetition_penalty=generation["repetition_penalty"], max_new_tokens=generation["max_new_tokens"],
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        self.model.generation_config = self.generation_config
        self.allowed_tokens = json_prefix_tokens(self.tokenizer, taxonomy, self.tokenizer.eos_token_id, generation["max_new_tokens"])
        self.torch = torch
        self.device = device
        self.device_details = {
            "name": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "torch": torch.__version__, "cuda": torch.version.cuda, "threads": torch.get_num_threads(),
        }
        self.prompt = config["system_prompt"]
        self.max_input_tokens = generation["max_input_tokens"]

    def __call__(self, text):
        safe_text = text
        for token in self.tokenizer.all_special_tokens:
            if token and token.startswith("<"):
                safe_text = safe_text.replace(token, token.replace("<", "‹"))
        messages = [{"role": "system", "content": self.prompt}, {"role": "user", "content": safe_text}]
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
        )
        length = inputs["input_ids"].shape[-1]
        if length > self.max_input_tokens:
            raise ContextLimit(f"Request uses {length} input tokens, limit is {self.max_input_tokens}")

        def next_tokens(batch_index, sequence):
            return self.allowed_tokens[tuple(sequence[length:].tolist())]

        with self.torch.inference_mode():
            sequence = self.model.generate(
                **inputs.to(self.model.device), generation_config=self.generation_config,
                prefix_allowed_tokens_fn=next_tokens,
            )[0]
        return self.tokenizer.decode(sequence[length:], skip_special_tokens=True)

    def synchronize(self):
        if self.device == "cuda":
            self.torch.cuda.synchronize()


class SmallLLMTriage:
    def __init__(self, taxonomy, config, generation):
        self.taxonomy = taxonomy
        self.config = config
        self.generation = generation

    def abstain(self, explanation, reason, called=False):
        return make_decision(
            self.taxonomy, self.taxonomy["unknown_category"], self.taxonomy["unknown_priority"],
            branch="small_llm", explanation=explanation, reason=reason,
            llm_called=called, llm_valid=False if called else None,
        )

    def __call__(self, text):
        if not text.strip():
            return self.abstain("Текст обращения отсутствует.", "empty_input")
        try:
            response = self.generation(text)
        except ContextLimit:
            return self.abstain("Текст превышает установленный лимит входа модели.", "context_limit")
        try:
            labels = decode_labels(response)
        except ValueError:
            message = "Ответ модели не соответствует схеме категории и приоритета."
            return self.abstain(message, "invalid_llm_response", called=True)

        incomplete = labels.category == self.taxonomy["unknown_category"] or labels.priority == self.taxonomy["unknown_priority"]
        explanation = "Языковая модель предложила категорию и приоритет по тексту обращения."
        if incomplete:
            explanation = "Модель указала, что для части классификации недостаточно информации."
        return make_decision(
            self.taxonomy, labels.category, labels.priority,
            branch="small_llm", explanation=explanation, reason="llm_uncertain" if incomplete else None,
            llm_called=True, llm_valid=True, trace={"prompt_version": self.config["prompt_version"]},
        )
