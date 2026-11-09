"""Session 3 - Fine-tuning component: Phi-3-mini + QLoRA on the LinkedIn pairs.

Adapted from the course component (Yoda exercise). Main differences: LinkedIn posts are
much longer than Yoda sentences (193 tokens on average, 508 max with the chat template),
so `max_seq_length` is 512 instead of 64 and the batch is smaller, with gradient accumulation.

Output:
- `model`: the LoRA adapters MERGED into the base model (fp16), plus the tokenizer.
- `metrics`: hyper-parameters + final train/eval losses logged to Kubeflow, and
  TensorBoard event files written under `metrics.path`.
"""

from kfp.dsl import Dataset, Input, Metrics, Model, Output, component


@component(
    # Same era as the pinned libraries: bitsandbytes 0.45 has no CUDA 12.9 binary (torch 2.8 image)
    base_image="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel",
    packages_to_install=[
        "transformers==4.46.3",
        "peft==0.13.2",
        "trl==0.12.2",
        "accelerate==1.1.1",
        "bitsandbytes==0.45.5",
        "datasets==3.1.0",
        "pandas>=2.2.0,<3",  # pandas 3 needs a newer fsspec than the one pinned by datasets
        "tensorboard>=2.18.0",
    ],
)
def fine_tuning_component(
    train_dataset: Input[Dataset],
    model: Output[Model],
    metrics: Output[Metrics],
    base_model_id: str = "microsoft/Phi-3-mini-4k-instruct",
    num_train_epochs: int = 3,
    learning_rate: float = 2e-4,
    lora_r: int = 8,
    lora_alpha: int = 16,
    validation_ratio: float = 0.1,
    max_train_samples: int = -1,
    seed: int = 42,
) -> None:
    """Fine-tune Phi-3 with LoRA (4-bit quantization) and save the merged model.

    Args:
        max_train_samples: limit the number of training rows (-1 = all), handy for quick runs.
    """
    import gc
    import json
    import logging
    import os
    import tempfile

    import pandas as pd
    import torch
    from datasets import Dataset as HFDataset
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("fine_tuning")

    # ---- 1. Hyper-parameters (isolated so they can be logged) ----
    hyperparameters = {
        "base_model_id": base_model_id,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": 0.05,
        "num_train_epochs": num_train_epochs,
        "learning_rate": learning_rate,
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 4,  # effective batch of 16 sequences
        "max_seq_length": 512,
        "validation_ratio": validation_ratio,
        "max_train_samples": max_train_samples,
        "seed": seed,
    }
    logger.info("Hyper-parameters: %s", hyperparameters)
    logger.info("CUDA available: %s", torch.cuda.is_available())

    # ---- 2. Data: CSV -> HF Dataset with a `messages` column ----
    df = pd.read_csv(train_dataset.path)
    if max_train_samples > 0:
        df = df.sample(n=min(max_train_samples, len(df)), random_state=seed)
    df["messages"] = df["messages"].apply(json.loads)
    dataset = HFDataset.from_pandas(df, preserve_index=False)

    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    tokenizer.pad_token = tokenizer.unk_token
    tokenizer.pad_token_id = tokenizer.unk_token_id

    # Apply the chat template ourselves: with `packing=True`, trl 0.12 expects a text column
    dataset = dataset.map(
        lambda ex: {"text": tokenizer.apply_chat_template(ex["messages"], tokenize=False)},
        remove_columns=["messages"],
    )
    split = dataset.train_test_split(test_size=validation_ratio, seed=seed)
    train_ds, eval_ds = split["train"], split["test"]
    logger.info("Train: %d rows | Validation: %d rows", len(train_ds), len(eval_ds))
    logger.info("Example: %r", train_ds[0]["text"])

    # ---- 3. Model: 4-bit quantized base + LoRA adapters ----
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float32,  # T4 GPUs do not support bf16
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id, device_map="cuda:0", quantization_config=bnb_config
    )
    base_model = prepare_model_for_kbit_training(base_model)

    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=hyperparameters["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["o_proj", "qkv_proj", "gate_up_proj", "down_proj"],
    )
    peft_model = get_peft_model(base_model, lora_config)
    trainable, total = peft_model.get_nb_trainable_parameters()
    logger.info("Trainable params: %d / %d (%.2f%%)", trainable, total, 100 * trainable / total)

    # ---- 4. Training ----
    os.makedirs(metrics.path, exist_ok=True)
    adapter_dir = tempfile.mkdtemp(prefix="phi3-linkedin-adapter-")
    sft_config = SFTConfig(
        output_dir=adapter_dir,
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        per_device_train_batch_size=hyperparameters["per_device_train_batch_size"],
        per_device_eval_batch_size=hyperparameters["per_device_train_batch_size"],
        auto_find_batch_size=True,
        gradient_accumulation_steps=hyperparameters["gradient_accumulation_steps"],
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_seq_length=hyperparameters["max_seq_length"],
        packing=True,
        dataset_text_field="text",
        optim="paged_adamw_8bit",
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="no",
        report_to=["tensorboard"],
        logging_dir=metrics.path,  # TensorBoard event files end up in the Metrics artifact
        seed=seed,
    )
    trainer = SFTTrainer(
        model=peft_model,
        processing_class=tokenizer,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
    )
    train_result = trainer.train()
    eval_result = trainer.evaluate()
    trainer.save_model(adapter_dir)

    # ---- 5. Log metrics + hyper-parameters to Kubeflow ----
    for key, value in hyperparameters.items():
        if isinstance(value, (int, float)):
            metrics.log_metric(f"hp_{key}", value)
    metrics.log_metric("trainable_params", trainable)
    metrics.log_metric("train_rows", len(train_ds))
    metrics.log_metric("train_loss", round(train_result.training_loss, 4))
    metrics.log_metric("eval_loss", round(eval_result["eval_loss"], 4))
    metrics.log_metric("train_runtime_s", round(train_result.metrics["train_runtime"], 1))
    logger.info("Train loss: %.4f | Eval loss: %.4f", train_result.training_loss, eval_result["eval_loss"])

    # ---- 6. Merge LoRA adapters into an fp16 base model and save ----
    del trainer, peft_model, base_model
    gc.collect()
    torch.cuda.empty_cache()

    fp16_base = AutoModelForCausalLM.from_pretrained(
        base_model_id, torch_dtype=torch.float16, device_map="cuda:0"
    )
    merged = PeftModel.from_pretrained(fp16_base, adapter_dir).merge_and_unload()
    os.makedirs(model.path, exist_ok=True)
    merged.save_pretrained(model.path, safe_serialization=True)
    tokenizer.save_pretrained(model.path)
    model.metadata.update({"base_model": base_model_id, "framework": "transformers", **hyperparameters})
    logger.info("Merged model saved to %s: %s", model.path, os.listdir(model.path))
