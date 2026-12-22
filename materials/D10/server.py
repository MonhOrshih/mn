"""Local Mongolian sentence-pair demo using the two five-epoch classifiers."""
import argparse
import hashlib
import json
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
HERE = Path(__file__).resolve().parent
RUN = HERE / "reference"
MIX = "paws_montree_mn60k"
NAMES = {"xlmr": "XLM-R", "mbert": "mBERT"}
APP_ID = "mn-local-pairs-v1"
MAX_BODY = 256 * 1024


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkpoint(key, user_path=None):
    """Bind the local weights, tokenizer and reported scores to one evaluation."""
    if user_path is not None:
        folder = user_path.resolve()
        for filename in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
            if not (folder / filename).is_file():
                raise FileNotFoundError(f"Expected {filename} in {folder}. See README.md.")
        return folder, dict(name=NAMES[key], model_sha256=digest(folder / "model.safetensors"),
                            limit=2000, reference=False)
    directory = RUN / "models" / key / MIX
    report = json.loads((RUN / "evaluation" / key / MIX / "result.json").read_bytes())
    spec = report["checkpoint"]
    manifest = directory / "final_manifest.json"
    files = json.loads(manifest.read_bytes())
    if ((spec["model"], spec["dataset"], spec["epochs"], spec["origin"]) != (key, MIX, 5, "MonTree-50k-epoch5")
            or digest(manifest) != spec["final_manifest_sha256"]
            or files["model.safetensors"]["sha256"] != spec["model_sha256"]):
        raise RuntimeError(f"Checkpoint does not match the 5-epoch evaluation for {key}")
    folder = directory / "final"
    for filename in ("config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors"):
        if digest(folder / filename) != files[filename]["sha256"]:
            raise RuntimeError(f"File verification failed: {folder / filename}")
    score = next(row for row in report["scores"] if row["test"] == "pooled")
    return folder, dict(name=NAMES[key], model_sha256=spec["model_sha256"], limit=spec["capacity"],
                        epochs=spec["epochs"], train_pairs=spec["train_rows"],
                        test_pairs=score["rows"], test_correct=score["correct"])


class PairClassifier:
    def __init__(self, device="auto", paths=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        torch.set_float32_matmul_precision("highest")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 3 * 2**30 else "cpu"
        self.device = device
        self.lock = threading.Lock()
        self.info, self.tokenizers, self.models = {}, {}, {}
        for key, name in NAMES.items():
            print(f"Loading {name} on {device}...", flush=True)
            path, info = checkpoint(key, paths[key] if paths else None)
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
            model, loading = AutoModelForSequenceClassification.from_pretrained(
                path, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa",
                output_loading_info=True)
            if any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
                raise RuntimeError(f"Failed to load all weights for {name}")
            cfg = model.config
            if cfg.model_type != {"mbert": "bert", "xlmr": "xlm-roberta"}[key] or cfg.id2label != {0: "not_paraphrase", 1: "paraphrase"}:
                raise RuntimeError(f"Unexpected classifier labels for {name}")
            # XLM-R has two reserved rows in its 2,002-entry position table.
            if not (cfg.max_position_embeddings - (2 if key == "xlmr" else 0) == tokenizer.model_max_length == info["limit"]):
                raise RuntimeError(f"Unexpected token limit for {name}")
            self.info[key], self.tokenizers[key] = info, tokenizer
            self.models[key] = model.to(device).eval()

    def health(self):
        # Preserve the original single-model fields for clients that omit "model".
        default = self.info["mbert"]
        return {"app": APP_ID, "models": self.info, "device": self.device, "default": "mbert",
                "limit": default["limit"], "model_sha256": default["model_sha256"]}

    def predict(self, first, second, model="mbert"):
        if any(not isinstance(s, str) or not s.strip() for s in (first, second)):
            raise ValueError("Хоёр өгүүлбэрээ хоёуланг нь оруулна уу.")
        if not isinstance(model, str):
            raise ValueError("Загвараа сонгоно уу.")
        key = model.strip().lower().replace("xlm-r", "xlmr")
        if key != "both" and key not in NAMES:
            raise ValueError("Загварын нэрийг xlmr, mbert эсвэл both гэж оруулна уу.")
        selected = list(NAMES) if key == "both" else [key]
        results = {}
        with self.lock, self.torch.inference_mode():
            for name in selected:
                pair = self.tokenizers[name](first.strip(), second.strip(), return_tensors="pt",
                                             truncation=False, return_token_type_ids=True, verbose=False)
                length = int(pair["input_ids"].shape[1])
                limit = self.info[name]["limit"]
                if length > limit:
                    raise ValueError(f"{NAMES[name]} загварт энэ хос {length:,} токентой. "
                                     f"Хязгаар нь {limit:,} токен. Өгүүлбэрээ богиносгоно уу.")
                if not {0, 1}.issubset(pair.sequence_ids(0)):
                    raise ValueError("Хоёр талд тус бүр уншигдах текст оруулна уу.")
                logits = self.models[name](**pair.to(self.device)).logits[0]
                if not self.torch.isfinite(logits).all():
                    raise RuntimeError("Invalid model output")
                label = int(logits.argmax())
                results[name] = dict(model=name, label=label,
                                     result=("Төсөөгүй", "Төсөөтэй")[label], tokens=length)
        if key == "both":
            return {"model": key, "results": results, "agree": results["xlmr"]["label"] == results["mbert"]["label"]}
        return results[key]


class Handler(BaseHTTPRequestHandler):
    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            # The browser may close a tab before a pending request finishes.
            pass

    def reply(self, status, body, content_type="application/json; charset=utf-8"):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.reply(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/health":
            self.reply(200, self.server.classifier.health())
        elif self.path == "/favicon.ico":
            self.reply(204, b"")
        else:
            self.reply(404, {"error": "Хуудас олдсонгүй."})

    def do_POST(self):
        if self.path != "/predict":
            return self.reply(404, {"error": "Хуудас олдсонгүй."})
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, {"error": "JSON хэлбэрээр оруулна уу."})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BODY:
                return self.reply(413, {"error": "Оруулсан текстийн хэмжээ хэтэрсэн эсвэл хоосон байна."})
            fields = json.loads(self.rfile.read(size))
            if not isinstance(fields, dict):
                raise ValueError("Хоёр өгүүлбэр оруулна уу.")
            result = self.server.classifier.predict(fields.get("text1"), fields.get("text2"),
                                                    fields.get("model", "mbert"))
        except (UnicodeError, json.JSONDecodeError, RecursionError):
            return self.reply(400, {"error": "Текстийг уншиж чадсангүй."})
        except ValueError as exc:
            return self.reply(422, {"error": str(exc)})
        except RuntimeError:
            return self.reply(500, {"error": "Загвар хариу гаргаж чадсангүй. Дахин оролдоно уу."})
        self.reply(200, result)

    def log_message(self, *_):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8774)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--xlmr", type=Path, help="Local XLM-R final/ directory")
    parser.add_argument("--mbert", type=Path, help="Local mBERT final/ directory")
    args = parser.parse_args()
    if bool(args.xlmr) != bool(args.mbert):
        parser.error("Pass --xlmr and --mbert together.")
    paths = {"xlmr": args.xlmr, "mbert": args.mbert} if args.xlmr else None
    if not paths and not all((RUN/"models"/key/MIX/"final"/"model.safetensors").is_file() for key in NAMES):
        parser.error("Weights are not distributed. Set --xlmr and --mbert to local final directories. See README.md.")
    url = f"http://127.0.0.1:{args.port}/"
    try:
        with urlopen(url + "health", timeout=2) as existing:
            health = json.load(existing)
            if not paths and health.get("app") == APP_ID and set(health.get("models", {})) == set(NAMES):
                if args.open:
                    webbrowser.open(url)
                print(url, flush=True)
                return
    except (URLError, TimeoutError, ValueError):
        pass
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print("Starting XLM-R + mBERT...", flush=True)
        server.classifier = PairClassifier(args.device, paths)
        print(url, flush=True)
        if args.open:
            threading.Timer(0.3, webbrowser.open, args=(url,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
