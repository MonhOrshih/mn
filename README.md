# Монгол өгүүлбэрийн хос өгөгдөл орчуулах систем

PAWS болон SNLI өгөгдлийн сангийн англи өгүүлбэрийн хосыг Монгол хэл рүү автоматаар орчуулж, сургалт болон туршилтад ашиглах CSV/XLSX файл бэлтгэх Python төсөл.

<p align="center">
  <strong>PAWS + SNLI → NLLB Translation → Mongolian Dataset → XLM-R Training</strong>
</p>

## Төслийн зорилго

Монгол хэлний **өгүүлбэрийн утгын төстэй байдал** болон **парафраз таних** загварт ашиглах өгөгдлийг автоматаар бэлтгэнэ.

- **PAWS** өгөгдлийг Монгол хэл рүү орчуулна.
- **SNLI** өгөгдлийг хоёр ангилалд хөрвүүлнэ.
- Орчуулгын үр дүнг SQLite cache-д хадгална.
- Ажил тасарсан үед өмнөх үр дүнгээс үргэлжлүүлнэ.
- CSV болон XLSX форматаар хадгална.

## Ашигласан технологи

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Facebook NLLB-200
- Pandas
- SQLite

## Орчуулгын загвар

```text
facebook/nllb-200-distilled-600M
```

Хэлний чиглэл:

```text
English: eng_Latn
Mongolian: khk_Cyrl
```

## Өгөгдлийн ангилал

### PAWS

PAWS-ийн анхны парафразын шошгыг хэвээр ашиглана.

```text
1 = Paraphrase
0 = Not paraphrase
```

### SNLI

SNLI өгөгдлийг дараах байдлаар хоёр ангилалд хөрвүүлнэ.

```text
entailment     → 1
contradiction  → 0
neutral        → хасна
```

## Суулгах

### 1. Repository-г татах

```bash
git clone <repository-url>
cd <repository-folder>
```

### 2. Virtual environment үүсгэх

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Шаардлагатай сангуудыг суулгах

```bash
pip install torch transformers datasets pandas openpyxl sentencepiece tqdm
```

## Ажиллуулах

PAWS болон SNLI-ийн бүх split-ийг орчуулж XLSX хэлбэрээр хадгалах жишээ:

```bash
python translate_paws_to_excel.py ^
  --datasets paws snli ^
  --splits all ^
  --output_dir translated_data ^
  --format xlsx
```

PowerShell, Linux эсвэл macOS дээр:

```bash
python translate_paws_to_excel.py \
  --datasets paws snli \
  --splits all \
  --output_dir translated_data \
  --format xlsx
```

Зөвхөн PAWS:

```bash
python translate_paws_to_excel.py --datasets paws --splits all
```

Зөвхөн SNLI:

```bash
python translate_paws_to_excel.py --datasets snli --splits all
```

> Скриптийн нэр өөр бол `translate_paws_to_excel.py` хэсгийг өөрийн үндсэн Python файлын нэрээр солино.

## Гаралтын бүтэц

```text
translated_data/
├── paws_train_mn.csv
├── paws_validation_mn.csv
├── paws_test_mn.csv
├── snli_train_mn.csv
├── snli_validation_mn.csv
├── snli_test_mn.csv
└── translation_cache.sqlite3
```

Үндсэн баганууд:

```text
sentence1
sentence2
sentence1_mn
sentence2_mn
label
```

## Translation cache

Орчуулсан өгүүлбэр бүр SQLite cache-д хадгалагдана.

```text
translated_data/translation_cache.sqlite3
```

Ингэснээр:

- нэг өгүүлбэрийг дахин орчуулахгүй;
- интернет эсвэл программ тасарсан үед үргэлжлүүлж ажиллуулна;
- GPU болон боловсруулах хугацааг хэмнэнэ.

## Том файлын анхааруулга

GitHub нэг файлыг хамгийн ихдээ 100 MB хэмжээтэйгээр энгийн Git push хийхийг зөвшөөрдөг. Тиймээс орчуулсан dataset болон cache файлууд repository-д орохгүй.

`.gitignore`:

```gitignore
translated_data/snli_train_mn.csv
translated_data/translation_cache.sqlite3
```

Бүх гаралтын файлыг GitHub-д оруулахгүй бол:

```gitignore
translated_data/
```

Том dataset-ийг хуваалцах шаардлагатай үед Git LFS, Hugging Face Hub, Google Drive эсвэл release attachment ашиглаж болно.

## Дараагийн хэрэглээ

Бэлтгэсэн Монгол өгөгдлийг `xlm-roberta-base` загвар дээр хоёр ангиллын sentence-pair classification хийхэд ашиглаж болно.

```text
Sentence 1 + Sentence 2
          ↓
      XLM-R Tokenizer
          ↓
XLM-RoBERTa Sequence Classifier
          ↓
Paraphrase / Not paraphrase
```

Сургалтын жишээ:

```bash
python app.py   --train_lang en+mn   --extra_dataset snli   --extra_translate_to_mn   --mt_num_beams 1   --mt_max_length 64   --mt_cache_mode reuse   --output_dir ./runs/paws_snli_enmn
```

## Төслийн бүтэц

```text
.
├── translate_paws_to_excel.py
├── app.py
├── translated_data/
├── runs/
├── requirements.txt
├── .gitignore
└── README.md
```

## Тайлбар

Энэхүү төсөл нь Монгол хэлний парафраз таних болон өгүүлбэрийн семантик төстэй байдлыг судлах зорилготой. Машин орчуулгын алдаа, өгөгдлийн хэмжээний ялгаа болон synthetic evaluation нь загварын үр дүнд нөлөөлж болохыг анхаарна.
