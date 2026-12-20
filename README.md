# ArTST for Arabic Speech Recognition

Fine-tuning **ArTST** (Arabic Text and Speech Transformer, Toyin et al., ArabicNLP 2023) on 12 hours of Common Voice Arabic, with a fully offline ONNX demo.
Speech Recognition System project, **Phase 2** (implementation of Paper 3 from our Phase 1 analysis).

| | |
|---|---|
| Model | `MBZUAI/artst_asr_v2` (151.2M parameters), fine-tuned end to end |
| Data | Common Voice 18 Arabic: 12 h train, 1 h dev, 2 h test |
| Headline result | **16.1% WER / 5.88% CER** on the held-out test set (zero-shot: 46.5% / 34.5%) |
| Demo | Gradio app running locally from ONNX (no PyTorch, no GPU) |

## Results

Held-out test set: 1,851 clips, 2 hours, 7,955 reference words. Scores use our `basic` Arabic normalisation (see below).

| Model | WER | CER | Real-time factor |
|---|---|---|---|
| ArTST v2, zero-shot | 46.5% | 34.47% | 0.0143 |
| **ArTST v2, fine-tuned (ours)** | **16.1%** | **5.88%** | **0.0084** |
| Relative change | -65% | -83% | |

Errors on the test set: 1,074 substitutions, 120 deletions, 87 insertions.

Dev WER during fine-tuning: 21.9% (zero-shot) -> 9.9% -> 8.7% -> 9.2% -> **8.1%** (epochs 1-4). The best-on-dev checkpoint is kept.

### Paper versus this implementation

| | Paper (Toyin et al.) | This repo |
|---|---|---|
| Test data | MGB-2 broadcast, 9.57 h | Common Voice read speech, 2 h |
| ASR fine-tuning data | MGB-2-1K, 1,005 h | Common Voice, 12 h |
| Pre-training | 4 x A100, 14 days | none, released checkpoint reused |
| WER / CER | 13.42% / 6.43% | 16.1% / 5.88% |
| Parameters | 155M | 151.2M |

The test sets differ, so compare the trend rather than the absolute numbers. Character accuracy is on par with the paper; the WER gap comes from the different test data and about 80x less fine-tuning data.

### Error breakdown (test WER)

| Gender | WER | | Age | WER |
|---|---|---|---|---|
| Male (776 clips) | 18.94% | | Teens (144) | 23.12% |
| Female (310) | 11.84% | | Twenties (590) | 19.11% |
| Unknown (765) | 14.94% | | Thirties (333) | 10.44% |
| | | | Forties (20) | 18.07% |
| | | | Unknown (764) | 14.78% |

About 41% of test clips carry no gender or age label, and the accent field is empty for every clip, so no dialect breakdown is possible.

## Repository contents

```
artst-arabic-asr/
├── Paper3_ArTST_Phase2_Submit.ipynb   # data, training, evaluation, error analysis, ONNX export
├── app.py                             # local Gradio demo (ONNX Runtime)
├── requirements.txt                   # packages for app.py
├── data/                              # supporting data files
├── results/                           # metrics, tables and plots produced by the notebook
└── onnx/                              # NOT in Git: download from Google Drive (see below)
```

## Quick start: run the demo locally

1. Clone this repository and install the packages:
   ```bash
   git clone https://github.com/EzzKhaled/artst-arabic-asr.git
   cd artst-arabic-asr
   pip install -r requirements.txt
   ```
2. Download the **ONNX zip** from the [Google Drive folder](https://drive.google.com/drive/folders/1mQ6qvrHIuLL1RwFqtKwEoNY1mlO_DzvS?usp=drive_link) and unzip it **next to `app.py`**. Keep the folder name `onnx`:
   ```
   artst-arabic-asr/
   ├── app.py
   ├── requirements.txt
   └── onnx/
       ├── encoder.onnx
       ├── decoder.onnx
       ├── onnx_config.json
       └── tokenizer and preprocessor files (spm_char.model, preprocessor_config.json, ...)
   ```
   Make sure `encoder.onnx` sits directly inside `onnx/`, not inside a second nested folder.
3. Start the app:
   ```bash
   python app.py
   ```
   It opens `http://127.0.0.1:7860`. Record a short Modern Standard Arabic sentence or upload an audio file (up to 30 s) and press **Transcribe**.

### Options

| Command | What it does |
|---|---|
| `python app.py --share` | also prints a temporary public `https://xxxx.gradio.live` link (valid about a week; your computer must stay on) |
| `python app.py --onnx-dir PATH` | use an ONNX folder stored somewhere else |
| `python app.py --port 7870` | use another port |
| `python app.py --host 0.0.0.0` | make the app reachable on your local network |
| `python app.py --int8` | use `encoder.int8.onnx` / `decoder.int8.onnx` if you exported them |
| `python app.py --no-browser` | do not open the browser automatically |

Microphone recording works from `127.0.0.1` or `localhost`. If the microphone is blocked, upload a file instead.

## Reproduce the training

Open `Paper3_ArTST_Phase2_Submit.ipynb` in Google Colab or Kaggle (a free T4 GPU is enough) and run the cells from top to bottom.

- **Data:** Common Voice 18 Arabic from Hugging Face. The notebook first tries the gated `Arabic-STT/common-voice-18-arabic`, then public mirrors (our run used the `MohamedRashad/common-voice-18-arabic` mirror). Official train/validation/test splits are subsampled to 12 h / 1 h / 2 h with seed 42. Clips of 1-15 s are kept.
- **Text normalisation:** `basic` = NFKC, Arabic-Indic digits to 0-9, diacritics and tatweel removed, Alif variants unified, punctuation and Latin letters removed. `strict` additionally collapses Ya/Alif-Maqsura, Ta-Marbuta/Ha and Hamza-on-carrier. The notebook reports both; `basic` is the headline.
- **Starting checkpoint:** the three released ArTST ASR checkpoints are compared on 200 dev clips (v1 66.9%, **v2 19.5%**, v3 39.2% WER) and the best one is kept.
- **Fine-tuning:** character-level cross-entropy with the released encoder-decoder, 4 epochs, effective batch 16 (8 x 2 accumulation), learning rate 2e-5 with 100 warm-up steps, mixed precision, feature encoder frozen, best-on-dev checkpointing.
- **Decoding:** greedy decoding. No language model.
- **Outputs:** checkpoints, metrics, plots and the ONNX export are written to the working directory (Google Drive on Colab).

## Notes and limitations

- Our Phase 1 report summarised ArTST's ASR fine-tuning as CTC-based. We first tried a CTC head trained from scratch, but it never learned (the loss stayed on the blank plateau in two experiments), so we fine-tuned the released **encoder-decoder** model with an autoregressive decoder instead.
- Read speech only; no dialect labels in the data; no language-model fusion.
- Test WER is about twice dev WER; the dev set is about 78% female speakers.
- Very short clips can trigger long unrelated output (decoder run-on), a known weakness of autoregressive decoding.
- It is not known whether the released checkpoint saw Common Voice during its own training.

## Downloads

| What | Where |
|---|---|
| Fine-tuned checkpoint and ONNX folder | [Google Drive](https://drive.google.com/drive/folders/1mQ6qvrHIuLL1RwFqtKwEoNY1mlO_DzvS?usp=drive_link) |
|  Companion repository (distilled Whisper, Paper 2) | [Whisper-Student](https://github.com/EzzKhaled/Whisper-Student) |

## References

1. H. O. Toyin, A. Djanibekov, A. Kulkarni, and H. Aldarmaki, "ArTST: Arabic text and speech transformer," in *Proc. ArabicNLP*, 2023, pp. 41-51.
2. J. Ao et al., "SpeechT5: Unified-modal encoder-decoder pre-training for spoken language processing," in *Proc. ACL*, 2022.
3. R. Ardila et al., "Common Voice: A massively-multilingual speech corpus," arXiv:1912.06670, 2019.

## Team

Ezz Eldien Khaled (8806), AbdelRahman Mohamed (9052), Ahmed Mohamed (8786).
