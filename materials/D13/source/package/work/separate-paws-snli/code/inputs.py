"""Native full-length token caches bound to one JSONL, tokenizer and model."""
import hashlib
import itertools
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from filelock import FileLock
from transformers import AutoTokenizer


CODE = Path(__file__).resolve().parent
DATA = CODE.parent
WORK = DATA.parent
OUTPUTS = WORK.parent / "outputs"
OUT = OUTPUTS / "PAWS-SNLI-separate"
CAPACITY = 2048
PROMPT = "task: sentence similarity | query: "
BASE = {
    "mbert": WORK / "joint-models/mbert",
    "xlmr": WORK / "joint-models/xlmr",
    "gemma2": Path.home() / ".cache/huggingface/hub/models--google--embeddinggemma-2/snapshots/f9972ac22e696a105c482202646979e33e4b5a1e",
}
TOKENIZERS = {
    "mbert": "f4a4d5bf7301717e261fafbe26e1eb967f6ba4cb3ae0ab7a29f4642ec229f386",
    "xlmr": "a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c",
    "gemma2": "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            row = json.loads(line)
            if type(row["label"]) is not int or row["label"] not in (0, 1):
                raise ValueError(f"Invalid binary label at {path}:{i}")
            if any(not isinstance(row[k], str) or not row[k].strip() for k in ("text1", "text2")):
                raise ValueError(f"Invalid sentence pair at {path}:{i}")
            yield row


def pack(out, path, kind, identity):
    tokenizer = AutoTokenizer.from_pretrained(BASE[kind], local_files_only=True, use_fast=True)
    if not tokenizer.is_fast or tokenizer.padding_side != "right":
        raise ValueError("Expected a native fast tokenizer with right padding")
    opts = dict(truncation=False, padding=False, return_attention_mask=False, verbose=False)
    labels, starts, offsets, pairs = [], [], [0], []
    sides = {}
    iterator = rows(path)
    with (out / "ids.bin").open("wb") as dest:
        while chunk := list(itertools.islice(iterator, 256)):
            left, right = ([r[k] for r in chunk] for k in ("text1", "text2"))
            labels.extend(r["label"] for r in chunk)
            if kind == "gemma2":
                unseen = [s for s in dict.fromkeys(left + right) if s not in sides]
                if unseen:
                    prompts = [PROMPT + s for s in unseen]
                    ids = tokenizer(prompts, **opts)["input_ids"]
                    for s, seq in zip(unseen, ids, strict=True):
                        if (seq[0], seq[-1]) != (tokenizer.bos_token_id, tokenizer.eos_token_id):
                            raise ValueError("Unexpected native prompt framing")
                        sides[s] = len(sides)
                else:
                    ids = []
                pairs.extend((sides[a], sides[b]) for a, b in zip(left, right, strict=True))
            else:
                enc = tokenizer(left, right, return_token_type_ids=True, **opts)
                ids = enc["input_ids"]
                for i, types in enumerate(enc["token_type_ids"]):
                    seq = enc.sequence_ids(i)
                    if 0 not in seq or 1 not in seq:
                        raise ValueError("Tokenizer produced an empty sentence")
                    if kind == "mbert":
                        cut = types.index(1)
                        expected = [0] * cut + [1] * (len(seq) - cut)
                    else:
                        cut, expected = 0, [0] * len(seq)
                    if types != expected:
                        raise ValueError("Unexpected native sentence-pair segment IDs")
                    starts.append(cut)
            flat = []
            for seq in ids:
                if not 0 < len(seq) <= CAPACITY:
                    raise ValueError(f"Found {len(seq)} tokens, exceeding supported capacity {CAPACITY}; no rows truncated")
                flat.extend(seq)
                offsets.append(offsets[-1] + len(seq))
            dest.write(np.asarray(flat, dtype="<i4").tobytes())
    if not labels:
        raise ValueError(f"No rows in {path}")
    np.save(out / "offsets.npy", np.asarray(offsets, dtype=np.int64), allow_pickle=False)
    np.save(out / "labels.npy", np.asarray(labels, dtype=np.uint8), allow_pickle=False)
    if kind == "gemma2":
        np.save(out / "pairs.npy", np.asarray(pairs, dtype=np.int32), allow_pickle=False)
    else:
        np.save(out / "starts.npy", np.asarray(starts, dtype=np.int32), allow_pickle=False)
    lengths = np.diff(offsets)
    write(out / "receipt.json", dict(**identity, rows=len(labels), labels_0_1=np.bincount(labels, minlength=2).tolist(),
          max_tokens=int(lengths.max()), truncated_rows=0,
          files={p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()}))


class Cache:
    def __init__(self, dataset, kind, split):
        self.bert = kind == "mbert"
        self.path = path = DATA / dataset / (split + ".jsonl")
        self.folder = folder = DATA / "tokens" / dataset / kind / split
        if sha(BASE[kind] / "tokenizer.json") != TOKENIZERS[kind]:
            raise ValueError("The requested tokenizer differs from the pinned tokenizer")
        identity = dict(dataset=dataset, model=kind, split=split, input_sha256=sha(path), capacity=CAPACITY,
                        tokenizer_sha256=TOKENIZERS[kind], builder_sha256=sha(Path(__file__)))
        folder.parent.mkdir(exist_ok=True, parents=True)
        with FileLock(str(folder) + ".lock"):
            if not folder.is_dir():
                with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
                    staged = Path(tmp) / "cache"
                    staged.mkdir()
                    pack(staged, path, kind, identity)
                    if sha(path) != identity["input_sha256"]:
                        raise ValueError("Input file changed while tokenizing")
                    os.replace(staged, folder)
            self.receipt = r = read(folder / "receipt.json")
            if any(r.get(k) != v for k, v in identity.items()) or any(sha(folder / k) != v for k, v in r["files"].items()):
                raise ValueError(f"Stale or damaged token cache at {folder}")
        self.ids = np.memmap(folder / "ids.bin", dtype="<i4", mode="r")
        self.offsets = np.load(folder / "offsets.npy", allow_pickle=False, mmap_mode="r")
        self.labels = np.load(folder / "labels.npy", allow_pickle=False, mmap_mode="r")
        self.lengths = self.lens = np.diff(self.offsets)
        if kind == "gemma2":
            self.pairs = np.load(folder / "pairs.npy", allow_pickle=False, mmap_mode="r")
            self.max_lengths = self.lengths[self.pairs].max(axis=1)
        else:
            self.starts = np.load(folder / "starts.npy", allow_pickle=False, mmap_mode="r")
            self.max_lengths = self.lengths
        if (len(self.labels) != r["rows"] or len(self.max_lengths) != len(self.labels) or
            self.offsets[0] != 0 or self.offsets[-1] != len(self.ids) or self.lengths.min() < 1 or self.lengths.max() != r["max_tokens"]):
            raise ValueError("Invalid row or token array boundaries")

    def tokens(self, index):
        return self.ids[self.offsets[index]:self.offsets[index + 1]]

    def batch(self, indices, pad, capacity):
        from train_joint import TokenRows
        return TokenRows.batch(self, indices, pad, capacity)
