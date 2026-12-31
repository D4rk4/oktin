"""Screened target checks. Set OKTIN_NATIVE for Thor and CK for real head weights."""
import os
import unittest
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from model import Model
from screened import ScreenedHead, _norms, _tile_mask, pack_head, quantize_rows
from weights import Weights, native, project


def simulate(x, w):
    q, sx = quantize_rows(x)
    bounds = w.new_empty((2, len(w) // 16), dtype=torch.float32)
    packed, sw = pack_head(w, bounds)
    approx = ((q.double() @ packed.double().T).float() * (sx[:, None] * sw)).bfloat16()
    return approx, _tile_mask(approx, x, w, _norms(x, q, sx), bounds)


class ScreeningTest(unittest.TestCase):
    def test_norm_and_quantization_residual(self):
        x = torch.tensor([[2., -2., 1.], [1e6, 0., 0.], [1e7, 0., 0.]])
        q = torch.tensor([[4, -4, 1], [1, 0, 0], [1, 0, 0]], dtype=torch.int8)
        norm, err = _norms(x, q, torch.tensor([.5, 1e6, 1e7]))
        torch.testing.assert_close(norm, torch.tensor([3., 1e6, torch.inf]))
        torch.testing.assert_close(err, torch.tensor([.5, 0., 0.]))

    def test_eligibility_requires_complete_tiles_and_both_kernels(self):
        api = SimpleNamespace(thor=True, oktin_q4_screened=Mock(), oktin_q4_draft_scores=Mock())
        head = MagicMock(is_cuda=True, dtype=torch.bfloat16, shape=(65536, 2048))
        head.__len__.return_value = 65536
        head.is_contiguous.return_value = True
        head.data_ptr.return_value = 256
        with patch.dict(os.environ, OKTIN_Q4_SCREENED_HEAD="1"), patch.object(
                ScreenedHead, "__init__", return_value=None):
            self.assertIsInstance(ScreenedHead.from_environment(api, head), ScreenedHead)
            for obj, attr, value in ((api, "thor", False), (head, "is_cuda", False),
                                      (head, "dtype", torch.float32), (head, "shape", (65536, 4096)),
                                      (head.data_ptr, "return_value", 2),
                                      (head.is_contiguous, "return_value", False),
                                      (head.__len__, "return_value", 65535),
                                      (head.__len__, "return_value", 32768),
                                      (head.__len__, "return_value", 65537)):
                previous = getattr(obj, attr)
                setattr(obj, attr, value)
                self.assertIsNone(ScreenedHead.from_environment(api, head))
                setattr(obj, attr, previous)
            for kernel in ("oktin_q4_screened", "oktin_q4_draft_scores"):
                partial = SimpleNamespace(thor=True, **{kernel: Mock()})
                self.assertIsNone(ScreenedHead.from_environment(partial, head))

    def test_tied_tiles_and_nonfinite_scores(self):
        x = torch.eye(2, 2048, dtype=torch.bfloat16)
        w = x.new_zeros(64, 2048)
        w[0] = w[47] = x[0]
        w[17] = x[1]
        _, mask = simulate(x, w)
        self.assertEqual(mask.tolist(), [True, True, True, False])
        for bad in (torch.nan, torch.inf, 1e30):
            x[1, 0] = bad
            self.assertTrue(simulate(x, w)[1].all())

    def test_residual_recovers_an_int8_loser_below_the_top_64(self):
        x = torch.ones(1, 2048, dtype=torch.bfloat16)
        x[0, -1] = 0
        w = x.new_zeros(96, 2048)
        w[0].fill_(1 / 256)
        w[0, -1] = 1  # Large unused channel rounds every other weight to zero.
        w[16:80].fill_(0.003)
        scores, mask = simulate(x, w)
        self.assertTrue((scores[0, 16:80] > scores[0, 0]).all())
        self.assertEqual((x.float() @ w.float().T).argmax().item(), 0)
        self.assertTrue(mask[0])
        self.assertFalse(mask[-1])

    def test_default_and_unsupported_paths_do_not_pack(self):
        head = torch.zeros(16, 2048, dtype=torch.bfloat16)
        api = SimpleNamespace(thor=True)
        for value in ("0", "1"):
            with patch.dict(os.environ, OKTIN_Q4_SCREENED_HEAD=value):
                self.assertIsNone(ScreenedHead.from_environment(api, head))
        with patch.dict(os.environ, OKTIN_Q4_SCREENED_HEAD="true"), self.assertRaises(ValueError):
            ScreenedHead.from_environment(api, head)

    def test_unsupported_width_uses_full_projection(self):
        api = SimpleNamespace(thor=False)
        head = torch.randn(16, 2048)
        screen = ScreenedHead(api, head)
        x = torch.randn(9, 2048)
        torch.testing.assert_close(screen.masked_logits(x, fp32=False), project(api, x, head))

    def test_only_argmax_uses_masked_logits(self):
        model = Model.__new__(Model)
        model.api = SimpleNamespace(thor=False, indexed_fp32_head=False)
        model.positions = SimpleNamespace(angles=lambda pos: None)
        model.embed = model.head = torch.eye(4)
        model.layers = []
        model.c = SimpleNamespace(hc_count=1)
        model.mixer = lambda x: (x[:, 0], None)
        model.screened_head = Mock()
        model.screened_head.masked_logits.return_value = torch.eye(4)[[2, 0]]
        ids = torch.tensor([1, 3])
        torch.testing.assert_close(model(ids, ids, 2), model.head[3])
        torch.testing.assert_close(model(ids, ids, 2, verify=True), model.head[ids])
        model.screened_head.masked_logits.assert_not_called()
        chosen, _ = model(ids, ids, 2, layers=(), verify=True)
        self.assertEqual(chosen.tolist(), [2, 0])
        model.screened_head.masked_logits.assert_called_once()


def graph_us(fn):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        ids = fn().argmax(-1)
    graph.replay()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(10)]
    for event in events:
        event.record()
        graph.replay()
    events[-1].synchronize()
    return ids, median(a.elapsed_time(b) * 1000 for a, b in zip(events, events[1:]))


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (11, 0),
                     "requires Thor")
class ThorTest(unittest.TestCase):
    @unittest.skipUnless(os.getenv("CK") and os.getenv("OKTIN_DFLASH2_DIR"), "requires both checkpoints")
    @torch.inference_mode()
    def test_shared_draft_table(self):
        from dflash import DFlash
        from test_drafts import check_draft_window
        from weights import config

        root = Path(os.environ["CK"])
        with torch.cuda.stream(torch.cuda.Stream()), patch.dict(os.environ, OKTIN_Q4_SCREENED_HEAD="1"):
            api = native(os.getenv("OKTIN_NATIVE", "/opt/oktin/libqwen4_native.so"))
            c = config(root, 262144)
            with Weights(root) as weights:
                embed = weights.cuda("embed_tokens.weight")
                head = embed if c.tie_word_embeddings else weights.cuda("lm_head.weight")
            screen = ScreenedHead.from_environment(api, head)
            model = SimpleNamespace(api=api, c=c, embed=embed, head=head, screened_head=screen)
            draft = DFlash(Path(os.environ["OKTIN_DFLASH2_DIR"]), model)
            self.assertIs(draft.screen, screen.table)
            x = embed[:draft.width]
            values, ids = draft.candidates(x)
            draft.screen = pack_head(head)
            torch.testing.assert_close(draft.candidates(x), (values, ids), rtol=0, atol=0)
            draft.screen = screen.table
            check_draft_window(draft)

    @torch.inference_mode()
    def test_all_widths_and_dynamic_graph_mask(self):
        with torch.cuda.stream(torch.cuda.Stream()), patch.dict(
                os.environ, OKTIN_Q4_SCREENED_HEAD="1", OKTIN_Q4_INDEXED_FP32_HEAD="1"):
            api = native(os.getenv("OKTIN_NATIVE", "/opt/oktin/libqwen4_native.so"))
            rng = torch.Generator(device="cuda").manual_seed(411)
            if os.getenv("CK"):
                with Weights(Path(os.environ["CK"])) as weights:
                    name = "lm_head.weight" if "lm_head.weight" in weights.shards else "embed_tokens.weight"
                    head = weights.cuda(name)
            else:
                head = torch.randn(65536, 2048, device="cuda", dtype=torch.bfloat16, generator=rng)
                head[0] = head[64]  # Separated equal winners in the aligned case.
            screen = ScreenedHead.from_environment(api, head)
            self.assertIsNotNone(screen)
            for n in range(1, 9):
                x = head[:n].clone()
                random = torch.empty_like(x).normal_(generator=rng)
                bad = random.clone()
                bad[0, 0] = torch.nan
                for fp32 in (False, True):
                    def check():
                        dense = project(api, x, head, fp32=fp32)
                        masked = screen.masked_logits(x, fp32=fp32)
                        return dense, masked

                    check()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                        dense, masked = check()
                    for kind, values in (("aligned", head[64:64+n]), ("random", random),
                                         ("tie", torch.zeros_like(x)), ("nonfinite", bad)):
                        x.copy_(values)
                        graph.replay()
                        keep = ~torch.isneginf(masked)
                        torch.testing.assert_close(masked[keep], dense[keep], rtol=0, atol=0, equal_nan=True)
                        self.assertTrue(torch.equal(masked.argmax(1), dense.argmax(1)))
                        if kind == "aligned":
                            self.assertFalse(keep.all())
                            if not os.getenv("CK"):
                                self.assertEqual(masked[0].argmax().item(), 0)
                        elif kind in ("tie", "nonfinite"):
                            self.assertTrue(keep.all())
                        if kind in ("aligned", "random") and n in (1, 4, 8):
                            baseline, full_us = graph_us(lambda: project(api, x, head, fp32=fp32))
                            actual, screen_us = graph_us(lambda: screen.masked_logits(x, fp32=fp32))
                            self.assertTrue(torch.equal(baseline, actual))
                            print(f"target n={n} fp32={fp32} {kind} kept={keep.float().mean().item():.4f} "
                                  f"full_us={full_us:.1f} screen_us={screen_us:.1f}", flush=True)


if __name__ == "__main__":
    unittest.main()
