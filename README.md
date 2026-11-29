# Experimental BART Text Summarization

An academic text summarization project that compares two implementation paths. The baseline uses a Hugging Face BART checkpoint fine-tuned on CNN/DailyMail. The experimental model adds a learned relative-position signal to the encoder output and a residual LSTM to the decoder output. The original academic submission is preserved in [deep learning code.txt](deep%20learning%20code.txt). Individual contributions to the original submission are undocumented.

## Install and test

Use Python 3.11–3.13 and a virtual environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m unittest discover -s tests -v
```

Tests use a tiny randomly initialized BART configuration. They check label shifting, masked loss, gradients through both custom layers, experimental inference, local checkpoint loading, and Gradio upload handling.

## Run the demo

```powershell
.\.venv\Scripts\python app.py
```

The first baseline launch downloads `facebook/bart-large-cnn`. The interface binds to localhost and accepts pasted text or a UTF-8 text file up to 1 MiB. Passing `--checkpoint checkpoints/experimental` selects a locally trained model. `--share` explicitly creates a public link.

## Optional training

```powershell
.\.venv\Scripts\python -m pip install -r requirements-training.txt
.\.venv\Scripts\python -m src.training --samples 100 --epochs 1 --output checkpoints/experimental
.\.venv\Scripts\python app.py --checkpoint checkpoints/experimental
```

The training command downloads the BART base weights and the CNN/DailyMail training split. It takes the first requested examples, sets seed 42 by default, and records mean training loss. The checkpoint includes model weights, model configuration, and tokenizer files.

## Architecture and limits

See [model architecture and evaluation limits](docs/architecture.md). Runtime tests establish that the implementation paths work on synthetic inputs. The repository reports no measured ROUGE score or accuracy improvement.
