"""数据下载、完整性校验及重复文本分组切分。"""

import hashlib
import html
import io
import json
import re
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import StratifiedGroupKFold

COMPETITION = "https://www.kaggle.com/competitions/nlp-getting-started"
MIRROR_COMMIT = "9308e052802324fefe986fb3fcf475f85458dca3"
MIRROR = f"https://raw.githubusercontent.com/ucbrise/kaggle-nlp-disasters/{MIRROR_COMMIT}/data"
FILES = ("train.csv", "test.csv", "sample_submission.csv")


def normalize_text(text: str) -> str:
    """保留否定词、话题词和表情；统一网址与用户引用以降低稀疏性。"""
    text = html.unescape(str(text)).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " urltoken ", text)
    text = re.sub(r"@\w+", " usertoken ", text)
    text = re.sub(r"[^\w\s'!?]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_frames(train, test, sample, strict=True):
    """拒绝缺列、空文本、重复 ID、非法标签与错误的提交顺序。"""
    for name, frame, required in [
        ("train", train, {"id", "keyword", "location", "text", "target"}),
        ("test", test, {"id", "keyword", "location", "text"}),
        ("sample", sample, {"id", "target"}),
    ]:
        if not required.issubset(frame.columns):
            raise ValueError(f"{name} 缺少列：{required - set(frame.columns)}")
        if frame.id.isna().any() or frame.id.duplicated().any():
            raise ValueError(f"{name} 的 ID 为空或重复")
        if not pd.api.types.is_integer_dtype(frame.id):
            raise ValueError(f"{name} 的 ID 必须是整数")
    for frame in (train, test):
        if frame.text.isna().any() or frame.text.str.strip().eq("").any():
            raise ValueError("存在空文本")
    if not set(train.target.unique()).issubset({0, 1}) or train.target.isna().any():
        raise ValueError("训练标签必须为 0/1")
    if "target" in test.columns:
        raise ValueError("Kaggle 测试集不应有标签")
    if not test.id.equals(sample.id):
        raise ValueError("样例提交 ID 与测试集顺序不一致")
    if set(train.id) & set(test.id):
        raise ValueError("训练和测试 ID 存在交集")
    if strict and (len(train), len(test), len(sample)) != (7613, 3263, 3263):
        raise ValueError("数据行数不符合原始竞赛数据，请检查下载内容")


def load_data(data_dir):
    directory = Path(data_dir)
    frames = tuple(pd.read_csv(directory / name) for name in FILES)
    validate_frames(*frames)
    return frames


def download_data(data_dir, source="mirror", archive=None):
    """镜像固定到提交版本；也可导入用户从 Kaggle 下载的原始 ZIP。"""
    directory = Path(data_dir)
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    if all((directory / name).exists() for name in FILES):
        load_data(directory)
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            for name in FILES:
                if sha256(directory / name) != manifest["files"][name]["sha256"]:
                    raise ValueError(f"{name} 哈希变化；请核实文件来源")
        else:
            _write_manifest(directory, {name: "local-existing" for name in FILES})
        return
    payloads, sources = {}, {}
    if archive:
        with zipfile.ZipFile(archive) as bundle:
            for name in FILES:
                payloads[name] = bundle.read(name)
                sources[name] = f"local-archive:{Path(archive).name}"
    elif source == "kaggle":
        # 官方命令行负责认证，不读取或打印用户密钥。
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory() as temporary:
            subprocess.run(
                [
                    "kaggle",
                    "competitions",
                    "download",
                    "-c",
                    "nlp-getting-started",
                    "-p",
                    temporary,
                ],
                check=True,
            )
            with zipfile.ZipFile(Path(temporary) / "nlp-getting-started.zip") as bundle:
                for name in FILES:
                    payloads[name] = bundle.read(name)
                    sources[name] = COMPETITION + "/data"
    else:
        for name in FILES:
            url = f"{MIRROR}/{name}"
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            payloads[name], sources[name] = response.content, url
    # 先校验全部内容，再落盘，避免半下载文件被当作完整数据。
    validate_frames(*(pd.read_csv(io.BytesIO(payloads[name])) for name in FILES))
    for name, content in payloads.items():
        temporary = directory / (name + ".part")
        temporary.write_bytes(content)
        temporary.replace(directory / name)
    _write_manifest(directory, sources)


def _write_manifest(directory, sources):
    manifest = {
        "competition": COMPETITION,
        "downloaded_at_utc": datetime.now(UTC).isoformat(),
        "note": "公开镜像用于复现实验，哈希保障本地一致性，不代表官方认证。遵循原竞赛规则。",
        "files": {
            name: {
                "source": sources[name],
                "sha256": sha256(directory / name),
                "bytes": (directory / name).stat().st_size,
            }
            for name in FILES
        },
    }
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def make_splits(train, seed=42, outer_folds=5, inner_folds=5):
    """约 64/16/20 切分；所有相同规范化文本始终属于同一分区。"""
    groups = train.text.map(normalize_text)
    outer = StratifiedGroupKFold(outer_folds, shuffle=True, random_state=seed)
    development, holdout = next(outer.split(train, train.target, groups))
    inner = StratifiedGroupKFold(inner_folds, shuffle=True, random_state=seed + 1)
    fit, validation = next(
        inner.split(
            train.iloc[development], train.target.iloc[development], groups.iloc[development]
        )
    )
    splits = {"train": development[fit], "validation": development[validation], "holdout": holdout}
    sets = [set(groups.iloc[index]) for index in splits.values()]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise AssertionError("分组泄漏")
    if len(np.unique(np.concatenate(list(splits.values())))) != len(train):
        raise AssertionError("切分没有完整覆盖数据")
    return splits, groups
