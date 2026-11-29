from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import BartConfig, BartForConditionalGeneration


class RelativePositionEncoding(nn.Module):
    def __init__(self, hidden_size, max_length):
        super().__init__()
        self.max_length = max_length
        self.distances = nn.Embedding(2 * max_length - 1, hidden_size)

    def forward(self, hidden, attention_mask):
        length = hidden.size(1)
        if length > self.max_length:
            raise ValueError("Input exceeds the relative position window")
        center = self.max_length - 1
        weights = self.distances.weight[center - length + 1:center + length]
        # Cross-correlation sums the embedding of each unmasked key's relative distance.
        mask = attention_mask.to(hidden.dtype).unsqueeze(1)
        offsets = F.conv1d(mask, weights.T.unsqueeze(1), padding=length - 1)
        return hidden + offsets.transpose(1, 2) / mask.sum(dim=-1, keepdim=True).clamp_min(1)


class EnhancedBARTSummarizer(nn.Module):
    def __init__(self, bart):
        super().__init__()
        self.bart = bart
        config = bart.config
        self.relative_encoding = RelativePositionEncoding(config.d_model, config.max_position_embeddings)
        self.post_decoder = nn.LSTM(config.d_model, config.d_model, num_layers=2, dropout=0.1, batch_first=True)
        self.post_norm = nn.LayerNorm(config.d_model)

    def encode(self, input_ids, attention_mask):
        hidden = self.bart.model.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.relative_encoding(hidden, attention_mask)

    def decode(self, ids, hidden, attention_mask):
        states = self.bart.model.decoder(
            input_ids=ids,
            attention_mask=ids.ne(self.bart.config.pad_token_id),
            encoder_hidden_states=hidden,
            encoder_attention_mask=attention_mask,
            use_cache=False,
        ).last_hidden_state
        recurrent, _ = self.post_decoder(states)
        return self.bart.lm_head(self.post_norm(recurrent + states)) + self.bart.final_logits_bias

    def forward(self, input_ids, attention_mask, labels):
        labels = labels.masked_fill(labels.eq(self.bart.config.pad_token_id), -100)
        decoder_inputs = self.bart.prepare_decoder_input_ids_from_labels(labels)
        logits = self.decode(decoder_inputs, self.encode(input_ids, attention_mask), attention_mask)
        loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100, reduction="sum")
        return {"logits": logits, "loss": loss / labels.ne(-100).sum().clamp_min(1)}

    @torch.inference_mode()
    def generate(self, input_ids, attention_mask, *, max_new_tokens=100):
        config = self.bart.config
        if not 1 <= max_new_tokens <= config.max_position_embeddings:
            raise ValueError("max_new_tokens must fit the decoder position window")
        hidden = self.encode(input_ids, attention_mask)
        tokens = input_ids.new_full((input_ids.size(0), 1), config.decoder_start_token_id)
        finished = torch.zeros(input_ids.size(0), dtype=torch.bool, device=input_ids.device)
        for _ in range(max_new_tokens):
            logits = self.decode(tokens, hidden, attention_mask)[:, -1, :]
            logits[:, config.pad_token_id] = -torch.inf
            next_token = logits.argmax(dim=-1).masked_fill(finished, config.pad_token_id)
            tokens = torch.cat((tokens, next_token[:, None]), dim=1)
            finished |= next_token.eq(config.eos_token_id)
            if finished.all():
                break
        return tokens

    def save_checkpoint(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.bart.config.save_pretrained(directory)
        torch.save(self.state_dict(), directory / "model.pt")

    @classmethod
    def load_checkpoint(cls, directory):
        config = BartConfig.from_pretrained(directory, local_files_only=True)
        model = cls(BartForConditionalGeneration(config))
        model.load_state_dict(torch.load(Path(directory) / "model.pt", map_location="cpu", weights_only=True))
        return model.eval()
