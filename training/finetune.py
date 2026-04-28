"""
QLoRA fine-tuning of LLaMA for HR domain.

Usage:
    python -m training.finetune --model meta-llama/Llama-3.2-3B-Instruct \
        --output training/output/hr-llama --epochs 3

Requirements:
    pip install transformers peft bitsandbytes trl accelerate datasets
"""

import argparse
import logging
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM

from training.dataset import build_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="QLoRA fine-tuning for HR chatbot")
    p.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
    p.add_argument("--output", default="training/output/hr-llama")
    p.add_argument("--extra_data", default=None, help="Path to extra JSONL training data")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max_seq_len", type=int, default=1024)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--hf_token", default=None)
    return p.parse_args()


def load_model_and_tokenizer(model_id: str, hf_token: str = None):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_id, token=hf_token, padding_side="right"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        token=hf_token,
    )
    model = prepare_model_for_kbit_training(model)
    return model, tokenizer


def apply_lora(model, lora_r: int, lora_alpha: int, lora_dropout: float):
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


def tokenize_dataset(dataset: Dataset, tokenizer, max_seq_len: int) -> Dataset:
    def tokenize(sample):
        return tokenizer(
            sample["text"],
            truncation=True,
            max_length=max_seq_len,
            padding=False,
        )

    return dataset.map(tokenize, remove_columns=dataset.column_names)


def main():
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading base model: {args.model}")
    model, tokenizer = load_model_and_tokenizer(args.model, args.hf_token)

    logger.info("Applying QLoRA adapters")
    model = apply_lora(model, args.lora_r, args.lora_alpha, args.lora_dropout)

    logger.info("Building dataset")
    dataset = build_dataset(args.extra_data)
    split = dataset.train_test_split(test_size=0.1, seed=42)
    train_ds = tokenize_dataset(split["train"], tokenizer, args.max_seq_len)
    eval_ds = tokenize_dataset(split["test"], tokenizer, args.max_seq_len)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=10,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",
        optim="paged_adamw_32bit",
        dataloader_num_workers=0,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        dataset_text_field="text",
        max_seq_length=args.max_seq_len,
    )

    logger.info("Starting training…")
    trainer.train()

    logger.info(f"Saving fine-tuned model to {output_dir}")
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    logger.info("Fine-tuning complete!")
    logger.info(f"Set USE_FINETUNED=true and FINETUNED_MODEL_PATH={output_dir} in .env to use it.")


if __name__ == "__main__":
    main()
