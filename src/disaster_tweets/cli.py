"""命令行入口。"""

import argparse
import json
import logging
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="灾难推文分类实验室")
    sub = parser.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download", help="下载或导入原始数据")
    download.add_argument("--data-dir", default="data/raw")
    download.add_argument("--source", choices=["mirror", "kaggle"], default="mirror")
    download.add_argument("--archive", help="Kaggle 原始 ZIP 的本地路径")
    run = sub.add_parser("run", help="运行完整实验")
    run.add_argument("--config", default="configs/default.yaml")
    run.add_argument("--gpu-model", choices=["deberta", "textcnn", "none"])
    run.add_argument("--resume", action="store_true", help="以相同配置续跑，复用已完成模型")
    report = sub.add_parser("report", help="从已有实验重新生成报告")
    report.add_argument("--config", default="configs/default.yaml")
    predict = sub.add_parser("predict", help="使用全量重训模型进行推理")
    predict.add_argument("--artifacts", default="artifacts")
    predict.add_argument("--text", help="单条英文推文")
    predict.add_argument("--input", help="包含 text 列的 CSV")
    predict.add_argument("--output", default="predictions.csv")
    predict.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    predict.add_argument("--model", help="默认使用验证集选中的模型")
    sub.add_parser("doctor", help="检查 Python、PyTorch 与实际 CUDA 运算")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    if args.command == "download":
        from disaster_tweets.data import download_data

        download_data(args.data_dir, args.source, args.archive)
        print(f"数据已就绪：{args.data_dir}")
    elif args.command == "doctor":
        doctor()
    elif args.command == "run":
        from disaster_tweets.pipeline import load_config, run_experiment

        config = load_config(args.config)
        if args.gpu_model:
            config["gpu_model"] = args.gpu_model
        output = Path(config["output_dir"])
        output.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(output / "run.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        logging.getLogger().addHandler(handler)
        run_experiment(config, resume=args.resume)
    elif args.command == "report":
        from disaster_tweets.pipeline import load_config
        from disaster_tweets.reporting import build_report

        build_report(load_config(args.config))
    else:
        if (args.text is None) == (args.input is None):
            parser.error("必须且只能提供 --text 或 --input 中的一项")
        predict_command(args)


def doctor():
    import platform

    import torch

    result = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        # 执行真正的矩阵乘法，验证编译架构与驱动兼容，不只检查设备可见性。
        matrix = torch.randn(128, 128, device="cuda")
        product = matrix @ matrix.T
        torch.cuda.synchronize()
        result.update(
            {
                "gpu": torch.cuda.get_device_name(),
                "capability": torch.cuda.get_device_capability(),
                "compiled_architectures": torch.cuda.get_arch_list(),
                "matmul_finite": bool(torch.isfinite(product).all().item()),
                "bf16": torch.cuda.is_bf16_supported(),
            }
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))


def predict_command(args):
    import pandas as pd

    from disaster_tweets.inference import predict

    frame = (
        pd.DataFrame({"text": [args.text]}) if args.text is not None else pd.read_csv(args.input)
    )
    if "text" not in frame.columns or frame.text.isna().any():
        raise ValueError("输入必须包含非空 text 列")
    scores, labels, name, score_type = predict(
        args.artifacts,
        frame.text.tolist(),
        args.model,
        args.device,
    )
    frame["score"], frame["target"] = scores, labels
    frame["model"], frame["score_type"] = name, score_type
    frame.to_csv(args.output, index=False)
    print(
        frame.to_json(orient="records", force_ascii=False, indent=2)
        if args.text is not None
        else f"已输出 {len(frame)} 条预测：{args.output}"
    )


if __name__ == "__main__":
    main()
