import os
import ssl
import logging

# Bypass corporate SSL
ssl._create_default_https_context = ssl._create_unverified_context
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""
os.environ["PYTHONHTTPSVERIFY"] = "0"

import httpx
_orig_client = httpx.Client.__init__
_orig_async_client = httpx.AsyncClient.__init__

def _patched_client(self, *args, **kwargs):
    kwargs.setdefault("verify", False)
    _orig_client(self, *args, **kwargs)

def _patched_async_client(self, *args, **kwargs):
    kwargs.setdefault("verify", False)
    _orig_async_client(self, *args, **kwargs)

httpx.Client.__init__ = _patched_client
httpx.AsyncClient.__init__ = _patched_async_client

from backend.core.config import settings

logger = logging.getLogger(__name__)


class LLMEngine:
    def __init__(self):
        self._loaded = False
        self._offline = False
        self.pipe = None
        self.tokenizer = None

    def load(self):
        if self._loaded or self._offline:
            return
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

            logger.info(f"Loading model: {settings.MODEL_NAME}")
            self.tokenizer = AutoTokenizer.from_pretrained(
                settings.MODEL_NAME,
                token=settings.HF_TOKEN or None,
                padding_side="left",
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            model = AutoModelForCausalLM.from_pretrained(
                settings.MODEL_NAME,
                device_map="auto",
                torch_dtype=torch.float32,
                token=settings.HF_TOKEN or None,
            )
            self.pipe = pipeline(
                "text-generation",
                model=model,
                tokenizer=self.tokenizer,
                max_new_tokens=settings.MAX_NEW_TOKENS,
                temperature=settings.TEMPERATURE,
                top_p=settings.TOP_P,
                do_sample=True,
                repetition_penalty=1.1,
                return_full_text=False,
            )
            self._loaded = True
            logger.info("Model loaded successfully.")

        except Exception as e:
            logger.warning(f"Could not load LLM ({e}). Using offline RAG-only mode.")
            self._offline = True

    def generate(self, user_message: str, context: str = "", history: list[dict] = None) -> str:
        self.load()

        # Offline fallback — format the retrieved context as the answer
        if self._offline or not self._loaded:
            return self._offline_answer(user_message, context)

        messages = [
            {"role": "system", "content": (
                "You are an expert HR assistant. Answer employee questions accurately "
                "and professionally based on company policies.\n\n"
                + (f"Use this context:\n{context}" if context else "")
            )},
        ]
        for h in (history or [])[-6:]:
            messages.append({"role": h["role"], "content": h["content"]})
        messages.append({"role": "user", "content": user_message})

        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        outputs = self.pipe(prompt)
        return outputs[0]["generated_text"].strip()

    def _offline_answer(self, question: str, context: str) -> str:
        if not context:
            return (
                "I'm running in offline mode (no AI model loaded). "
                "Please upload an HR document using the sidebar and enable "
                "**Use Document Context (RAG)** to get answers from your documents."
            )
        return (
            f"**Answer based on your HR documents:**\n\n"
            f"{context}\n\n"
            f"---\n"
            f"*Note: Running in document-retrieval mode. "
            f"The above is the most relevant section from your uploaded documents "
            f"for the question: \"{question}\"*"
        )

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def model_name(self) -> str:
        if self._offline:
            return "offline-rag-mode"
        return settings.MODEL_NAME


llm_engine = LLMEngine()
