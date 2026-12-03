"""小型预训练 DeBERTa 微调：原生 PyTorch 循环，避免复杂训练框架。"""

import html
import logging
import math
import re

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from disaster_tweets.neural import resolve_device, seed_everything

LOGGER = logging.getLogger(__name__)


def prepare_text(text):
    """预训练模型保留大小写和标点，仅统一网址、引用和 HTML 实体。"""
    text = html.unescape(str(text))
    text = re.sub(r"https?://\S+|www\.\S+", "http", text)
    return re.sub(r"@\w+", "@user", text).strip()


def make_loader(texts, tokenizer, config, labels=None, shuffle=False, seed=42):
    encoded = tokenizer(
        [prepare_text(t) for t in texts],
        truncation=True,
        max_length=config["max_length"],
        padding=False,
    )
    examples = [{key: value[i] for key, value in encoded.items()} for i in range(len(texts))]
    if labels is not None:
        for example, label in zip(examples, labels, strict=True):
            example["labels"] = int(label)
    return DataLoader(
        examples,
        batch_size=config["batch_size"],
        shuffle=shuffle,
        num_workers=0,
        collate_fn=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8),
        generator=torch.Generator().manual_seed(seed),
    )


@torch.inference_mode()
def predict_transformer(model, tokenizer, texts, config):
    model.eval()
    device = next(model.parameters()).device
    use_amp = bool(config["amp"] and device.type == "cuda" and torch.cuda.is_bf16_supported())
    probabilities = []
    for batch in make_loader(texts, tokenizer, config):
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(**batch).logits
        probabilities.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(probabilities) if probabilities else np.array([], dtype=float)


def train_transformer(texts, labels, config, seed, validation=None, fixed_epochs=None):
    seed_everything(seed)
    device = resolve_device(config["device"])
    source, revision = config["model_name"], config["revision"]
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        source,
        revision=revision,
        num_labels=2,
        id2label={0: "非灾难", 1: "灾难"},
        label2id={"非灾难": 0, "灾难": 1},
    ).to(device)
    loader = make_loader(texts, tokenizer, config, labels, True, seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    epochs = fixed_epochs if fixed_epochs is not None else config["epochs"]
    accumulation = config["gradient_accumulation"]
    steps = math.ceil(len(loader) / accumulation) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(steps * config["warmup_ratio"]),
        num_training_steps=steps,
    )
    use_amp = bool(config["amp"] and device.type == "cuda" and torch.cuda.is_bf16_supported())
    history, best_state, best_epoch, best_f1, stale = [], None, 1, -1, 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader):
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = model(**batch).loss
            total_loss += loss.item() * len(batch["labels"])
            # 最后不足 accumulation 个批次时，按实际批次数归一化梯度。
            group_start = (step // accumulation) * accumulation
            group_size = min(accumulation, len(loader) - group_start)
            (loss / group_size).backward()
            if (step + 1) % accumulation == 0 or step + 1 == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if (step + 1) % 100 == 0:
                LOGGER.info("DeBERTa epoch %d batch %d/%d", epoch, step + 1, len(loader))
        record = {"epoch": epoch, "train_loss": total_loss / len(texts)}
        if validation is not None:
            scores = predict_transformer(model, tokenizer, validation[0], config)
            score = f1_score(validation[1], scores >= 0.5, zero_division=0)
            record["validation_f1"] = float(score)
            if score > best_f1 + 1e-6:
                best_f1, best_epoch, stale = score, epoch, 0
                best_state = {
                    key: value.detach().cpu().clone() for key, value in model.state_dict().items()
                }
            else:
                stale += 1
        else:
            best_epoch = epoch
        LOGGER.info("DeBERTa epoch %d: %s", epoch, record)
        history.append(record)
        if validation is not None and stale >= config["patience"]:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    stats = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "amp_bfloat16": use_amp,
        "best_epoch": best_epoch,
        "parameters": sum(p.numel() for p in model.parameters()),
        "peak_memory_mb": torch.cuda.max_memory_allocated() / 1024**2
        if device.type == "cuda"
        else 0,
        "model_name": source,
        "revision": model.config._commit_hash or revision,
        "effective_batch_size": config["batch_size"] * accumulation,
    }
    return model, tokenizer, history, stats


def save_transformer(directory, model, tokenizer, config):
    import json
    from pathlib import Path

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory, safe_serialization=True)
    tokenizer.save_pretrained(directory)
    (directory / "experiment_config.json").write_text(json.dumps(config, indent=2))


def load_transformer(directory, device="cpu"):
    import json
    from pathlib import Path

    model = AutoModelForSequenceClassification.from_pretrained(directory).to(device).eval()
    # 4.57.x 可能把本地大词表误判为 Mistral；DeBERTa 保持原始分词规则。
    tokenizer = AutoTokenizer.from_pretrained(directory, fix_mistral_regex=False)
    config = json.loads((Path(directory) / "experiment_config.json").read_text())
    return model, tokenizer, config
