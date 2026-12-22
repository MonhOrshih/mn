@echo off
setlocal

REM Translate every PAWS and binary SNLI split to Mongolian.
REM Completed rows are cached, so the command can be safely restarted.

py translate_paws_snli_all.py ^
  --datasets paws snli ^
  --splits all ^
  --output_dir translated_data ^
  --format xlsx ^
  --snli_neutral drop ^
  --mt_batch_size 8 ^
  --chunk_size 1000

pause
