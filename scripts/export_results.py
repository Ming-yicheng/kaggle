"""只导出适合版本管理的实验快照，保留大模型与原始数据在本地。"""

import hashlib
import json
import shutil
from pathlib import Path

SUMMARY_FILES = (
    "config.json",
    "metrics.json",
    "data_audit.json",
    "data_hashes.json",
    "environment.json",
    "training_history.json",
    "refit.json",
    "verification.json",
    "topics.json",
    "keyword_slices.csv",
    "submission.csv",
)


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / "results"
    sources = [(root / "artifacts" / name, output / name) for name in SUMMARY_FILES]
    sources += [
        (root / "reports" / name, output / name)
        for name in ("index.html", "model_comparison.csv", "report-preview.png")
    ]
    sources += [
        (path, output / "figures" / path.name)
        for path in sorted((root / "reports/figures").glob("*"))
        if path.suffix in {".png", ".svg"}
    ]
    missing = [str(source.relative_to(root)) for source, _ in sources if not source.is_file()]
    if missing:
        raise FileNotFoundError(f"请先完成实验与验证，缺少产物：{missing}")
    manifest = {}
    for source, target in sources:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        content = target.read_bytes()
        manifest[str(target.relative_to(output))] = {
            "source": str(source.relative_to(root)),
            "bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        }
    (output / "snapshot_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"已导出 {len(sources)} 个展示文件到 results/，不包含模型或原始数据。")


if __name__ == "__main__":
    main()
