"""在本机 CUDA 上从零训练 TextCNN，支持早停与独立推理。"""

import copy
import logging
import random
from collections import Counter

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from disaster_tweets.data import normalize_text

LOGGER = logging.getLogger(__name__)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # 固定算法选择；CUDA 浮点计算跨版本仍可能有微小差异。
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(4)


def resolve_device(requested):
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("配置要求 CUDA，但当前 PyTorch 无法使用 GPU；请运行 doctor 检查")
    return torch.device(requested)


def build_vocabulary(texts, max_vocab):
    counter = Counter(token for text in texts for token in normalize_text(text).split())
    # 排序使相同词频的词在每次运行中顺序一致。
    words = sorted(counter, key=lambda word: (-counter[word], word))[: max_vocab - 2]
    return {"<PAD>": 0, "<UNK>": 1, **{word: i + 2 for i, word in enumerate(words)}}


def encode_texts(texts, vocabulary, max_length):
    encoded = np.zeros((len(texts), max_length), dtype=np.int64)
    for i, text in enumerate(texts):
        tokens = normalize_text(text).split()[:max_length]
        ids = [vocabulary.get(token, 1) for token in tokens] or [1]
        encoded[i, : len(ids)] = ids
    return encoded


class TextCNN(nn.Module):
    """多尺度卷积提取局部词序特征，掩码池化排除填充位置。"""

    def __init__(self, vocab_size, config):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, config["embedding_dim"], padding_idx=0)
        self.convolutions = nn.ModuleList(
            [
                nn.Conv1d(config["embedding_dim"], config["filters"], k, padding=k // 2)
                for k in config["kernels"]
            ]
        )
        self.dropout = nn.Dropout(config["dropout"])
        self.classifier = nn.Linear(config["filters"] * len(config["kernels"]), 1)

    def forward(self, tokens):
        mask = tokens.ne(0).unsqueeze(1)
        embedded = self.dropout(self.embedding(tokens)).transpose(1, 2)
        pooled = [
            torch.relu(conv(embedded)).masked_fill(~mask, -1e4).amax(dim=2)
            for conv in self.convolutions
        ]
        return self.classifier(self.dropout(torch.cat(pooled, dim=1))).squeeze(1)


def make_loader(texts, labels, vocabulary, config, shuffle, seed):
    tokens = torch.from_numpy(encode_texts(texts, vocabulary, config["max_length"]))
    labels = torch.tensor(np.asarray(labels), dtype=torch.float32)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        TensorDataset(tokens, labels),
        batch_size=config["batch_size"],
        shuffle=shuffle,
        num_workers=0,
        generator=generator,
    )


def train_textcnn(texts, labels, config, seed, validation=None, fixed_epochs=None):
    """调参阶段仅查看验证集；全量重训时使用已选轮数，完全不查看留出标签。"""
    seed_everything(seed)
    device = resolve_device(config["device"])
    vocabulary = build_vocabulary(texts, config["max_vocab"])
    model = TextCNN(len(vocabulary), config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    criterion = nn.BCEWithLogitsLoss()
    loader = make_loader(texts, labels, vocabulary, config, True, seed)
    use_amp = bool(config["amp"] and device.type == "cuda" and torch.cuda.is_bf16_supported())
    history, best_state, best_epoch, best_f1, stale = [], None, 1, -1, 0
    epochs = fixed_epochs if fixed_epochs is not None else config["epochs"]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for tokens, target in loader:
            tokens, target = tokens.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = criterion(model(tokens), target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(target)
        record = {"epoch": epoch, "train_loss": total_loss / len(texts)}
        if validation is not None:
            probabilities = predict_textcnn(model, vocabulary, validation[0], config)
            score = f1_score(validation[1], probabilities >= 0.5, zero_division=0)
            record["validation_f1"] = float(score)
            LOGGER.info(
                "TextCNN epoch %02d loss %.4f validation F1 %.4f",
                epoch,
                record["train_loss"],
                score,
            )
            if score > best_f1 + 1e-6:
                best_f1, best_epoch, stale = score, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                stale += 1
        else:
            best_epoch = epoch
            LOGGER.info("TextCNN 全量重训 epoch %02d loss %.4f", epoch, record["train_loss"])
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
        "vocab_size": len(vocabulary),
        "peak_memory_mb": torch.cuda.max_memory_allocated() / 1024**2
        if device.type == "cuda"
        else 0,
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    return model, vocabulary, history, stats


@torch.inference_mode()
def predict_textcnn(model, vocabulary, texts, config):
    device = next(model.parameters()).device
    model.eval()
    tokens = encode_texts(texts, vocabulary, config["max_length"])
    scores = []
    for start in range(0, len(tokens), config["batch_size"]):
        batch = torch.from_numpy(tokens[start : start + config["batch_size"]]).to(device)
        scores.append(torch.sigmoid(model(batch)).float().cpu().numpy())
    return np.concatenate(scores) if scores else np.array([], dtype=float)


def save_textcnn(path, model, vocabulary, config):
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save({"state_dict": state, "vocabulary": vocabulary, "config": config}, path)


def load_textcnn(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = TextCNN(len(checkpoint["vocabulary"]), checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint["vocabulary"], checkpoint["config"]
