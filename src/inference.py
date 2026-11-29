import logging
from pathlib import Path

import torch
from transformers import AutoTokenizer, BartForConditionalGeneration

from src.model import EnhancedBARTSummarizer


logger = logging.getLogger(__name__)
LENGTHS = {"Short": 60, "Medium": 100, "Long": 150}
MAX_UPLOAD = 1024 * 1024


def read_text(text, upload_path):
    if upload_path:
        with Path(upload_path).open("rb") as handle:
            data = handle.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise ValueError("The text file exceeds 1 MiB.")
        text = data.decode("utf-8-sig")
    if not text or not text.strip():
        raise ValueError("Enter text or upload a UTF-8 file.")
    return text.strip()


def make_summarizer(checkpoint=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if checkpoint:
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        model = EnhancedBARTSummarizer.load_checkpoint(checkpoint)
        label = "Experimental BART checkpoint"
    else:
        baseline = "facebook/bart-large-cnn"
        tokenizer = AutoTokenizer.from_pretrained(baseline)
        model = BartForConditionalGeneration.from_pretrained(baseline)
        label = "Pretrained BART CNN/DailyMail baseline"
    model.to(device).eval()

    def summarize(text, upload, length):
        try:
            text = read_text(text, upload)
        except (OSError, UnicodeError):
            return "Unable to read the upload as UTF-8 text."
        except ValueError as error:
            return str(error)
        config = model.bart.config if checkpoint else model.config
        inputs = tokenizer(text, truncation=True, max_length=min(512, config.max_position_embeddings),
                           return_tensors="pt").to(device)
        try:
            with torch.inference_mode():
                tokens = model.generate(
                    input_ids=inputs.input_ids,
                    attention_mask=inputs.attention_mask,
                    max_new_tokens=min(LENGTHS.get(length, 100), config.max_position_embeddings),
                )
            result = tokenizer.decode(tokens[0], skip_special_tokens=True).strip()
        except (RuntimeError, ValueError):
            logger.warning("Summary generation failed")
            return "Summary generation failed. Try a shorter input."
        return result or "The model returned an empty summary."

    return label, summarize
