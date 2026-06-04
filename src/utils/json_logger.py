import json
from datetime import datetime
from pathlib import Path


def _get_arg(args, name, default=None):
    if isinstance(args, dict):
        return args.get(name, default)
    return getattr(args, name, default)


def base_record(args):
    return {
        "time": datetime.now().isoformat(timespec="seconds"),
        "args": args,
    }


def append_jsonl(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def auto_log_path(args, root="runs"):
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    keep_ratio = _get_arg(args, "aff_keep_ratio", _get_arg(args, "keep_ratio", "na"))
    lambda_align = _get_arg(args, "aff_lambda_align", _get_arg(args, "lambda_align", "na"))
    lambda_fuse = _get_arg(args, "aff_lambda_fuse", _get_arg(args, "lambda_fuse", "na"))
    reducer = _get_arg(args, "aff_reducer", _get_arg(args, "aggregator", "na"))

    tag = (
        f"way{_get_arg(args, 'way')}_shot{_get_arg(args, 'shot')}_query{_get_arg(args, 'query')}"
        f"_kr{keep_ratio}_la{lambda_align}_lf{lambda_fuse}"
        f"_reducer{reducer}_T{_get_arg(args, 'temperature')}_seed{_get_arg(args, 'seed')}"
    )

    out_dir = Path(root) / str(_get_arg(args, "dataset", "dataset")) / tag / str(_get_arg(args, "eval_split", "test"))
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{ts}.jsonl"

def log_result(args, acc_mean, acc_ci95, root="runs"):
    path = auto_log_path(args, root=root)
    args_payload = args if isinstance(args, dict) else vars(args)
    rec = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "dataset": _get_arg(args, "dataset", "dataset"),
        "split": _get_arg(args, "eval_split", "test"),
        "args": args_payload,
        "acc_mean": float(acc_mean),
        "acc_ci95": float(acc_ci95),
    }
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return str(path)
