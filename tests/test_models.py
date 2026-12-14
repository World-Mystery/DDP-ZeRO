import unittest

import torch

from models import DecoderTransformer, prepare_batches


class DecoderTests(unittest.TestCase):
    def test_changing_future_tokens_preserves_prefix_logits(self):
        torch.manual_seed(2026)
        model = DecoderTransformer(vocab_size=128, seq_len=16, d_model=32, n_heads=4, n_layers=2)
        tokens = torch.arange(16).unsqueeze(0)
        changed = tokens.clone()
        changed[:, 9:] += 20

        with torch.no_grad():
            logits = model(tokens)
            changed_logits = model(changed)

        self.assertEqual(logits.shape, (1, 16, 128))
        torch.testing.assert_close(logits[:, :9], changed_logits[:, :9], rtol=0, atol=0)
        self.assertFalse(torch.equal(logits[:, 9:], changed_logits[:, 9:]))

    def test_sequence_cannot_exceed_position_embeddings(self):
        model = DecoderTransformer(vocab_size=4, seq_len=1, d_model=4, n_heads=1, n_layers=1)
        with self.assertRaisesRegex(ValueError, "configured sequence length"):
            model(torch.tensor([[0, 1]]))

    def test_next_token_targets_and_rank_streams(self):
        options = dict(vocab_size=128, seq_len=16, batch_size=4, steps=3, seed=2026, device="cpu")
        batches, digest = prepare_batches(rank=0, **options)
        replay, replay_digest = prepare_batches(rank=0, **options)
        _, other_digest = prepare_batches(rank=1, **options)
        self.assertEqual(digest, replay_digest)
        self.assertNotEqual(digest, other_digest)
        for (inputs, targets), (replay_inputs, replay_targets) in zip(batches, replay):
            self.assertEqual(inputs.shape, (4, 16))
            self.assertEqual(inputs.dtype, torch.long)
            self.assertEqual(targets.dtype, torch.long)
            self.assertTrue(torch.equal(inputs[:, 1:], targets[:, :-1]))
            self.assertTrue(torch.equal(inputs, replay_inputs))
            self.assertTrue(torch.equal(targets, replay_targets))


if __name__ == "__main__":
    unittest.main()
