import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers import BartConfig, BartForConditionalGeneration

from src.model import EnhancedBARTSummarizer


class SummarizerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        config = BartConfig(vocab_size=24, d_model=8, max_position_embeddings=16,
                            encoder_layers=1, decoder_layers=1, encoder_attention_heads=2,
                            decoder_attention_heads=2, encoder_ffn_dim=16, decoder_ffn_dim=16)
        self.model = EnhancedBARTSummarizer(BartForConditionalGeneration(config)).eval()
        self.source = torch.tensor([[0, 6, 2, 1]])
        self.mask = self.source.ne(1)
        self.labels = torch.tensor([[0, 5, 2, 1]])

    def test_shift_and_masked_loss(self):
        with patch.object(self.model, "decode", wraps=self.model.decode) as decode:
            result = self.model(self.source, self.mask, self.labels)
        self.assertEqual(decode.call_args.args[0].tolist(), [[2, 0, 5, 2]])
        self.assertEqual(result["logits"].shape, (1, 4, 24))
        torch.testing.assert_close(result["loss"], F.cross_entropy(result["logits"][0, :3], self.labels[0, :3]))
        result["loss"].backward()
        for parameter in (self.model.relative_encoding.distances.weight, self.model.post_decoder.weight_ih_l0):
            self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_generation_uses_experimental_modules(self):
        with patch.object(self.model.relative_encoding, "forward", wraps=self.model.relative_encoding.forward) as relative:
            with patch.object(self.model.post_decoder, "forward", wraps=self.model.post_decoder.forward) as lstm:
                tokens = self.model.generate(self.source, self.mask, max_new_tokens=3)
        relative.assert_called_once()
        self.assertGreaterEqual(lstm.call_count, 1)
        self.assertLessEqual(tokens.size(1), 4)

    def test_padding_does_not_change_real_encoder_positions(self):
        short = self.model.encode(self.source[:, :3], self.mask[:, :3])
        padded = self.model.encode(self.source, self.mask)
        torch.testing.assert_close(short, padded[:, :3])

    def test_checkpoint_round_trip_offline(self):
        with tempfile.TemporaryDirectory() as directory:
            self.model.save_checkpoint(directory)
            reloaded = EnhancedBARTSummarizer.load_checkpoint(directory)
        torch.testing.assert_close(reloaded(self.source, self.mask, self.labels)["logits"],
                                   self.model(self.source, self.mask, self.labels)["logits"])
