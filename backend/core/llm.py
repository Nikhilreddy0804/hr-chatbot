import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from backend.core.config import settings
import logging

try:
    from transformers import BitsAndBytesConfig
    from peft import PeftModel
    _QUANTIZATION_AVAILABLE = torch.cuda.is_available()
except ImportError:
    _QUANTIZATION_AVAILABLE = False

logger = logging.getLogger(__name__)

HR_SYSTEM_PROMPT = """You are an expert HR assistant for a company. You help employees with questions about:
- Company policies and procedures
- Leave and attendance management
- Benefits and compensation
- Onboarding and offboarding
- Performance management
- Compliance and legal requirements
- Employee relations

Always provide accurate, professional, and empathetic responses. When referencing company policies, cite the relevant section. If you are unsure, say so clearly and recommend consulting the HR department directly."""


class LLMEngine:
    def __init__(self):
        self.tokenizer = None
        self.model = None
        self.pipe = None
        self._loaded = False

    def load(self):
        if self._loaded:
            return

        logger.info(f"Loading model: {settings.MODEL_NAME}")
        logger.info(f"Quantization available (CUDA): {_QUANTIZATION_AVAILABLE}")

        model_id = (
            settings.FINETUNED_MODEL_PATH
            if settings.USE_FINETUNED
            else settings.MODEL_NAME
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            token=settings.HF_TOKEN or None,
            padding_side="left",
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        load_kwargs = dict(
            token=settings.HF_TOKEN or None,
            device_map="auto",
        )

        if _QUANTIZATION_AVAILABLE:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            load_kwargs["torch_dtype"] = torch.bfloat16
        else:
            # CPU fallback — no quantization
            load_kwargs["torch_dtype"] = torch.float32

        base_model = AutoModelForCausalLM.from_pretrained(
            settings.MODEL_NAME if settings.USE_FINETUNED else model_id,
            **load_kwargs,
        )

        if settings.USE_FINETUNED and _QUANTIZATION_AVAILABLE:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(base_model, settings.FINETUNED_MODEL_PATH)
            self.model = self.model.merge_and_unload()
        else:
            self.model = base_model

        self.pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            max_new_tokens=settings.MAX_NEW_TOKENS,
            temperature=settings.TEMPERATURE,
            top_p=settings.TOP_P,
            do_sample=True,
            repetition_penalty=1.1,
            return_full_text=False,
        )

        self._loaded = True
        logger.info("Model loaded successfully")

    def build_prompt(self, user_message: str, context: str, history: list[dict]) -> str:
        messages = [{"role": "system", "content": HR_SYSTEM_PROMPT}]

        if context:
            messages[0]["content"] += f"\n\nUse the following HR policy context to answer:\n\n{context}"

        for h in history[-6:]:
            messages.append({"role": h["role"], "content": h["content"]})

        messages.append({"role": "user", "content": user_message})

        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def generate(self, user_message: str, context: str = "", history: list[dict] = None) -> str:
        self.load()
        prompt = self.build_prompt(user_message, context, history or [])
        outputs = self.pipe(prompt)
        return outputs[0]["generated_text"].strip()

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def model_name(self) -> str:
        if settings.USE_FINETUNED:
            return f"fine-tuned-llama ({settings.FINETUNED_MODEL_PATH})"
        return settings.MODEL_NAME


llm_engine = LLMEngine()
