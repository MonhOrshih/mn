#!/usr/bin/env python3
"""
Translate all PAWS and SNLI sentence pairs from English to Mongolian.

Default behaviour:
- Downloads PAWS and SNLI from Hugging Face.
- Processes train, validation, and test splits.
- PAWS: keeps every row.
- SNLI: removes invalid and neutral rows, then maps
    entailment -> label 1
    contradiction -> label 0
  This matches the binary PAWS+SNLI experiment setup.
- Saves each dataset/split separately.
- Uses a persistent SQLite translation cache and resumable CSV checkpoints.

Example:
    python translate_paws_snli_all.py \
        --datasets paws snli \
        --splits all \
        --output_dir translated_data \
        --format xlsx

To translate every valid SNLI row including neutral examples:
    python translate_paws_snli_all.py --snli_neutral keep

Required packages:
    pip install pandas torch transformers datasets openpyxl sentencepiece
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sqlite3
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


# -----------------------------------------------------------------------------
# Device and model helpers
# -----------------------------------------------------------------------------


def get_device(requested: str = "auto"):
    requested = requested.lower()

    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested, but torch.cuda.is_available() is False.")
        return torch.device("cuda")

    if requested == "cpu":
        return torch.device("cpu")

    if requested == "directml":
        try:
            import torch_directml  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "DirectML requested, but torch-directml is not installed. "
                "Install it with: pip install torch-directml"
            ) from exc
        return torch_directml.device()

    if requested != "auto":
        raise ValueError("--device must be one of: auto, cuda, directml, cpu")

    if torch.cuda.is_available():
        return torch.device("cuda")

    try:
        import torch_directml  # type: ignore

        return torch_directml.device()
    except ImportError:
        return torch.device("cpu")


def resolve_lang_id(tokenizer, lang_code: str) -> int:
    """Resolve an NLLB language token across tokenizer versions."""
    mapping = getattr(tokenizer, "lang_code_to_id", None)
    if mapping and lang_code in mapping:
        return int(mapping[lang_code])

    if hasattr(tokenizer, "get_lang_id"):
        try:
            return int(tokenizer.get_lang_id(lang_code))
        except Exception:
            pass

    token_id = tokenizer.convert_tokens_to_ids(lang_code)
    if token_id is not None and token_id != tokenizer.unk_token_id:
        return int(token_id)

    raise ValueError(
        f"Could not resolve language code '{lang_code}'. "
        "Check the NLLB tokenizer and language code."
    )


def load_mt(
    model_name: str,
    src_lang: str,
    tgt_lang: str,
    device,
    fp16: bool = False,
):
    print(f"[MT] Loading tokenizer/model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model_kwargs = {}
    if fp16 and str(device).startswith("cuda"):
        model_kwargs["torch_dtype"] = torch.float16

    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, **model_kwargs)
    model = model.to(device)
    model.eval()

    if hasattr(tokenizer, "src_lang"):
        tokenizer.src_lang = src_lang
    elif hasattr(tokenizer, "set_src_lang_special_tokens"):
        try:
            tokenizer.set_src_lang_special_tokens(src_lang)
        except Exception:
            pass

    forced_bos_token_id = resolve_lang_id(tokenizer, tgt_lang)
    print(
        f"[MT] device={device} | src={src_lang} | tgt={tgt_lang} | "
        f"forced_bos={forced_bos_token_id}"
    )
    return tokenizer, model, forced_bos_token_id


def _translate_batch(
    batch: Sequence[str],
    tokenizer,
    model,
    device,
    forced_bos_token_id: int,
    max_length: int,
    num_beams: int,
) -> List[str]:
    encoded = tokenizer(
        list(batch),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}

    generated = model.generate(
        **encoded,
        max_length=max_length,
        num_beams=num_beams,
        forced_bos_token_id=forced_bos_token_id,
    )
    return tokenizer.batch_decode(generated, skip_special_tokens=True)


def translate_uncached_texts(
    texts: Sequence[str],
    tokenizer,
    model,
    device,
    forced_bos_token_id: int,
    batch_size: int,
    max_length: int,
    num_beams: int,
) -> List[str]:
    """Translate texts, reducing batch size automatically after an OOM."""
    results: List[str] = []
    current_batch_size = max(1, int(batch_size))
    i = 0

    with torch.inference_mode():
        while i < len(texts):
            batch = texts[i : i + current_batch_size]
            try:
                translated = _translate_batch(
                    batch,
                    tokenizer,
                    model,
                    device,
                    forced_bos_token_id,
                    max_length,
                    num_beams,
                )
                results.extend(translated)
                i += len(batch)
            except RuntimeError as exc:
                message = str(exc).lower()
                is_memory_error = "out of memory" in message or "allocate" in message
                if not is_memory_error or current_batch_size == 1:
                    raise

                current_batch_size = max(1, current_batch_size // 2)
                print(
                    f"[MT][WARN] Memory error. Retrying with batch_size={current_batch_size}."
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    return results


# -----------------------------------------------------------------------------
# Persistent translation cache
# -----------------------------------------------------------------------------


class TranslationCache:
    def __init__(
        self,
        path: Path,
        model_name: str,
        src_lang: str,
        tgt_lang: str,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.model_name = model_name
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS translations (
                cache_key TEXT PRIMARY KEY,
                source_text TEXT NOT NULL,
                translated_text TEXT NOT NULL,
                model_name TEXT NOT NULL,
                src_lang TEXT NOT NULL,
                tgt_lang TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.commit()
        self.conn.close()

    def _key(self, text: str) -> str:
        payload = "\x1f".join(
            [self.model_name, self.src_lang, self.tgt_lang, text]
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def get_many(self, texts: Sequence[str]) -> Dict[str, str]:
        unique_texts = list(dict.fromkeys(texts))
        keys = [self._key(text) for text in unique_texts]
        found_by_key: Dict[str, str] = {}

        # SQLite commonly limits one query to 999 bound variables.
        for start in range(0, len(keys), 900):
            key_chunk = keys[start : start + 900]
            if not key_chunk:
                continue
            placeholders = ",".join("?" for _ in key_chunk)
            rows = self.conn.execute(
                f"SELECT cache_key, translated_text FROM translations "
                f"WHERE cache_key IN ({placeholders})",
                key_chunk,
            ).fetchall()
            found_by_key.update({key: value for key, value in rows})

        return {
            text: found_by_key[self._key(text)]
            for text in unique_texts
            if self._key(text) in found_by_key
        }

    def put_many(self, pairs: Sequence[Tuple[str, str]]) -> None:
        rows = [
            (
                self._key(source),
                source,
                translated,
                self.model_name,
                self.src_lang,
                self.tgt_lang,
            )
            for source, translated in pairs
        ]
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO translations
            (cache_key, source_text, translated_text, model_name, src_lang, tgt_lang)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.conn.commit()

    def translate(
        self,
        texts: Sequence[object],
        tokenizer,
        model,
        device,
        forced_bos_token_id: int,
        batch_size: int,
        max_length: int,
        num_beams: int,
    ) -> List[str]:
        clean_texts = ["" if value is None else str(value) for value in texts]
        unique_texts = list(dict.fromkeys(clean_texts))

        cached = self.get_many(unique_texts)
        cached.setdefault("", "")
        missing = [text for text in unique_texts if text not in cached]

        if missing:
            translations = translate_uncached_texts(
                missing,
                tokenizer,
                model,
                device,
                forced_bos_token_id,
                batch_size,
                max_length,
                num_beams,
            )
            new_pairs = list(zip(missing, translations))
            self.put_many(new_pairs)
            cached.update(dict(new_pairs))

        return [cached[text] for text in clean_texts]


# -----------------------------------------------------------------------------
# Dataset loading and normalization
# -----------------------------------------------------------------------------


@dataclass
class DatasetSpec:
    name: str
    hf_name: str
    hf_config: Optional[str]
    text1_column: str
    text2_column: str


DATASET_SPECS = {
    "paws": DatasetSpec(
        name="paws",
        hf_name="google-research-datasets/paws",
        hf_config="labeled_final",
        text1_column="sentence1",
        text2_column="sentence2",
    ),
    "snli": DatasetSpec(
        name="snli",
        hf_name="stanfordnlp/snli",
        hf_config=None,
        text1_column="premise",
        text2_column="hypothesis",
    ),
}

RELATION_NAMES = {
    -1: "invalid",
    0: "entailment",
    1: "neutral",
    2: "contradiction",
}


def load_hf_dataset(spec: DatasetSpec):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "The 'datasets' package is required. Install it with: pip install datasets"
        ) from exc

    print(f"[DATA] Loading {spec.name}: {spec.hf_name}")
    if spec.hf_config:
        return load_dataset(spec.hf_name, spec.hf_config)
    return load_dataset(spec.hf_name)


def prepare_split(dataset_name: str, split_ds, snli_neutral: str):
    """Return a normalized Hugging Face Dataset for one split."""
    if dataset_name == "paws":
        required = {"sentence1", "sentence2", "label"}
        missing = required.difference(split_ds.column_names)
        if missing:
            raise ValueError(f"PAWS is missing columns: {sorted(missing)}")

        def map_paws(example):
            return {
                "dataset": "paws",
                "sentence1": example["sentence1"],
                "sentence2": example["sentence2"],
                "label": int(example["label"]),
            }

        keep_columns = ["id"] if "id" in split_ds.column_names else []
        mapped = split_ds.map(map_paws)
        wanted = keep_columns + ["dataset", "sentence1", "sentence2", "label"]
        remove = [column for column in mapped.column_names if column not in wanted]
        return mapped.remove_columns(remove) if remove else mapped

    if dataset_name != "snli":
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    required = {"premise", "hypothesis", "label"}
    missing = required.difference(split_ds.column_names)
    if missing:
        raise ValueError(f"SNLI is missing columns: {sorted(missing)}")

    # Invalid rows have label -1 and cannot be used reliably.
    split_ds = split_ds.filter(lambda example: int(example["label"]) in (0, 1, 2))

    if snli_neutral == "drop":
        split_ds = split_ds.filter(lambda example: int(example["label"]) in (0, 2))
    elif snli_neutral not in ("keep", "zero"):
        raise ValueError("snli_neutral must be one of: drop, keep, zero")

    def map_snli(example):
        original_label = int(example["label"])
        if original_label == 0:
            binary_label: Optional[int] = 1
        elif original_label == 2:
            binary_label = 0
        elif snli_neutral == "zero":
            binary_label = 0
        else:
            binary_label = None

        return {
            "dataset": "snli",
            "sentence1": example["premise"],
            "sentence2": example["hypothesis"],
            "snli_label": original_label,
            "relation": RELATION_NAMES[original_label],
            "label": binary_label,
        }

    mapped = split_ds.map(map_snli)
    wanted = [
        "dataset",
        "sentence1",
        "sentence2",
        "snli_label",
        "relation",
        "label",
    ]
    remove = [column for column in mapped.column_names if column not in wanted]
    return mapped.remove_columns(remove) if remove else mapped


# -----------------------------------------------------------------------------
# Resumable output helpers
# -----------------------------------------------------------------------------


def count_csv_rows(path: Path) -> int:
    if not path.exists() or path.stat().st_size == 0:
        return 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            next(reader)
        except StopIteration:
            return 0
        return sum(1 for _ in reader)


def append_dataframe_csv(df: pd.DataFrame, path: Path, write_header: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(
        path,
        mode="w" if write_header else "a",
        header=write_header,
        index=False,
        encoding="utf-8-sig" if write_header else "utf-8",
        lineterminator="\n",
    )


def csv_to_xlsx(csv_path: Path, xlsx_path: Path, sheet_name: str) -> None:
    try:
        from openpyxl import Workbook
    except ImportError as exc:
        raise ImportError(
            "openpyxl is required for Excel output. Install it with: pip install openpyxl"
        ) from exc

    print(f"[SAVE] Converting CSV to Excel: {xlsx_path}")
    workbook = Workbook(write_only=True)
    worksheet = workbook.create_sheet(title=sheet_name[:31])

    numeric_columns = {"id", "label", "snli_label"}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            header = []
        worksheet.append(header)
        numeric_indexes = {
            index for index, name in enumerate(header) if name in numeric_columns
        }

        for row in reader:
            converted = []
            for index, value in enumerate(row):
                if index in numeric_indexes:
                    if value == "":
                        converted.append(None)
                        continue
                    try:
                        converted.append(int(float(value)))
                        continue
                    except ValueError:
                        pass
                converted.append(value)
            worksheet.append(converted)

    xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(xlsx_path)


def process_split(
    dataset_name: str,
    split_name: str,
    split_ds,
    output_dir: Path,
    output_format: str,
    suffix: str,
    chunk_size: int,
    limit: Optional[int],
    overwrite: bool,
    cache: TranslationCache,
    tokenizer,
    model,
    device,
    forced_bos_token_id: int,
    mt_batch_size: int,
    mt_max_length: int,
    mt_num_beams: int,
) -> None:
    total_rows = len(split_ds)
    if limit is not None:
        total_rows = min(total_rows, max(0, limit))
        split_ds = split_ds.select(range(total_rows))

    stem = f"{dataset_name}_{split_name}{suffix}"
    csv_path = output_dir / f"{stem}.csv"
    partial_path = output_dir / f"{stem}.partial.csv"
    xlsx_path = output_dir / f"{stem}.xlsx"

    final_path = csv_path if output_format == "csv" else xlsx_path
    if final_path.exists() and not overwrite:
        print(f"[SKIP] Already exists: {final_path}")
        return

    if overwrite:
        for path in (partial_path, csv_path, xlsx_path):
            if path.exists():
                path.unlink()

    # If an earlier run completed CSV but not XLSX, reuse it.
    if output_format == "xlsx" and csv_path.exists() and not partial_path.exists():
        csv_to_xlsx(csv_path, xlsx_path, f"{dataset_name}_{split_name}")
        return

    completed = count_csv_rows(partial_path)
    if completed > total_rows:
        raise RuntimeError(
            f"Checkpoint has {completed} rows, but source split has only {total_rows}. "
            "Run again with --overwrite."
        )

    print(
        f"[RUN] {dataset_name}/{split_name}: total={total_rows}, "
        f"resume_from={completed}"
    )
    started = time.time()

    for start in range(completed, total_rows, chunk_size):
        end = min(start + chunk_size, total_rows)
        chunk = split_ds.select(range(start, end)).to_pandas()

        chunk["split"] = split_name
        translated1 = cache.translate(
            chunk["sentence1"].tolist(),
            tokenizer,
            model,
            device,
            forced_bos_token_id,
            mt_batch_size,
            mt_max_length,
            mt_num_beams,
        )
        translated2 = cache.translate(
            chunk["sentence2"].tolist(),
            tokenizer,
            model,
            device,
            forced_bos_token_id,
            mt_batch_size,
            mt_max_length,
            mt_num_beams,
        )
        chunk[f"sentence1{suffix}"] = translated1
        chunk[f"sentence2{suffix}"] = translated2

        # Keep metadata first and translated columns next to their originals.
        preferred = ["dataset", "split"]
        if "id" in chunk.columns:
            preferred.append("id")
        preferred.extend(["sentence1", f"sentence1{suffix}", "sentence2", f"sentence2{suffix}"])
        preferred.extend(
            column
            for column in ["snli_label", "relation", "label"]
            if column in chunk.columns
        )
        remaining = [column for column in chunk.columns if column not in preferred]
        chunk = chunk[preferred + remaining]

        append_dataframe_csv(
            chunk,
            partial_path,
            write_header=(start == 0 and completed == 0),
        )

        elapsed = max(0.001, time.time() - started)
        processed_this_run = end - completed
        rows_per_sec = processed_this_run / elapsed
        remaining_rows = total_rows - end
        eta_seconds = remaining_rows / rows_per_sec if rows_per_sec > 0 else 0
        print(
            f"[PROGRESS] {dataset_name}/{split_name}: {end}/{total_rows} "
            f"({100 * end / max(total_rows, 1):.2f}%) | "
            f"ETA {eta_seconds / 3600:.2f} h"
        )

    if total_rows == 0 and not partial_path.exists():
        # Write an empty file with the expected columns.
        empty = split_ds.to_pandas()
        empty["split"] = split_name
        empty[f"sentence1{suffix}"] = pd.Series(dtype=str)
        empty[f"sentence2{suffix}"] = pd.Series(dtype=str)
        append_dataframe_csv(empty, partial_path, write_header=True)

    if csv_path.exists():
        csv_path.unlink()
    partial_path.replace(csv_path)
    print(f"[SAVE] CSV complete: {csv_path}")

    if output_format == "xlsx":
        csv_to_xlsx(csv_path, xlsx_path, f"{dataset_name}_{split_name}")
        print(f"[SAVE] Excel complete: {xlsx_path}")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Translate all PAWS and SNLI splits into Mongolian."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["paws", "snli"],
        default=["paws", "snli"],
        help="Datasets to translate. Default: paws snli",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["all"],
        help="train validation test, or all. Default: all",
    )
    parser.add_argument(
        "--output_dir",
        default="./translated_data",
        help="Directory for translated files and cache.",
    )
    parser.add_argument(
        "--format",
        choices=["csv", "xlsx"],
        default="xlsx",
        help="Final output format. XLSX mode also keeps the CSV source file.",
    )
    parser.add_argument(
        "--suffix",
        default="_mn",
        help="Suffix for translated columns. Default: _mn",
    )
    parser.add_argument(
        "--snli_neutral",
        choices=["drop", "keep", "zero"],
        default="drop",
        help=(
            "drop: remove neutral; keep: keep neutral with blank binary label; "
            "zero: map neutral to binary label 0. Default: drop"
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional row limit per split for testing. Default: all rows.",
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=1000,
        help="Rows written per checkpoint. Default: 1000",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete existing outputs/checkpoints and start again.",
    )

    parser.add_argument(
        "--mt_model_name",
        default="facebook/nllb-200-distilled-600M",
    )
    parser.add_argument("--src_lang", default="eng_Latn")
    parser.add_argument("--tgt_lang", default="khk_Cyrl")
    parser.add_argument("--mt_batch_size", type=int, default=8)
    parser.add_argument("--mt_max_length", type=int, default=128)
    parser.add_argument("--mt_num_beams", type=int, default=1)
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "directml", "cpu"],
        default="auto",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Use float16 model weights on CUDA.",
    )
    return parser.parse_args()


def resolve_requested_splits(requested: Sequence[str], available: Iterable[str]) -> List[str]:
    available_list = list(available)
    if "all" in requested:
        preferred = ["train", "validation", "test"]
        return [split for split in preferred if split in available_list] + [
            split
            for split in available_list
            if split not in preferred
        ]

    missing = [split for split in requested if split not in available_list]
    if missing:
        raise ValueError(
            f"Requested splits not available: {missing}. Available: {available_list}"
        )
    return list(requested)


def main() -> int:
    args = parse_args()
    if args.chunk_size < 1:
        raise ValueError("--chunk_size must be at least 1")
    if args.mt_batch_size < 1:
        raise ValueError("--mt_batch_size must be at least 1")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device(args.device)
    print(f"[SYSTEM] Python: {sys.version.split()[0]}")
    print(f"[SYSTEM] Torch: {torch.__version__}")
    print(f"[SYSTEM] Device: {device}")
    print(f"[SYSTEM] Output: {output_dir}")

    tokenizer, model, forced_bos_token_id = load_mt(
        args.mt_model_name,
        args.src_lang,
        args.tgt_lang,
        device,
        fp16=args.fp16,
    )

    cache = TranslationCache(
        output_dir / "translation_cache.sqlite3",
        args.mt_model_name,
        args.src_lang,
        args.tgt_lang,
    )

    try:
        for dataset_name in args.datasets:
            spec = DATASET_SPECS[dataset_name]
            dataset_dict = load_hf_dataset(spec)
            splits = resolve_requested_splits(args.splits, dataset_dict.keys())

            for split_name in splits:
                prepared = prepare_split(
                    dataset_name,
                    dataset_dict[split_name],
                    args.snli_neutral,
                )
                process_split(
                    dataset_name=dataset_name,
                    split_name=split_name,
                    split_ds=prepared,
                    output_dir=output_dir,
                    output_format=args.format,
                    suffix=args.suffix,
                    chunk_size=args.chunk_size,
                    limit=args.limit,
                    overwrite=args.overwrite,
                    cache=cache,
                    tokenizer=tokenizer,
                    model=model,
                    device=device,
                    forced_bos_token_id=forced_bos_token_id,
                    mt_batch_size=args.mt_batch_size,
                    mt_max_length=args.mt_max_length,
                    mt_num_beams=args.mt_num_beams,
                )
    finally:
        cache.close()

    print("[DONE] All requested datasets and splits are complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
