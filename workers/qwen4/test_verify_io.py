"""Short verification against the unfused convolution and group expansion."""
import unittest
from types import SimpleNamespace
import torch

from attention import Attention, Conv


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (11, 0),
                     "requires Thor")
class VerifyIO(unittest.TestCase):
    def test_column_scores_and_order_include_ties_and_masked_suffix(self):
        torch.manual_seed(1731)
        bank = torch.randn(82048, 128, device="cuda", dtype=torch.bfloat16)
        attn = Attention.__new__(Attention)
        attn.api = SimpleNamespace(bulk=True)
        attn.pool = bank
        attn.columns = bank.T.contiguous()
        attn.i, attn.j = 4, 128
        for width in (512, 1024, 2048, 4096, 8192, 16384, 32768, 33792, 40960, 65536, 67584, 81920):
            keys = bank[:width].float()
            for n in range(1, 9):
                q = torch.randn(n, 4, 128, device="cuda", dtype=bank.dtype)
                if n > 1:
                    q[-1].zero_()
                ref = (q.float() @ keys.T).relu_().sum(1)
                got = attn._scores(q, width)
                self.assertTrue(torch.equal(got, ref), (n, width, (got != ref).sum().item()))
                valid = max(512, width - 193)
                for scores in (ref, got):
                    scores[:, valid:] = -torch.inf
                self.assertTrue(torch.equal(got.topk(512, sorted=False).indices,
                                            ref.topk(512, sorted=False).indices))

    def test_prefill_and_verify_keep_the_same_keys_after_rejection(self):
        from attention import Positions

        torch.manual_seed(517)
        attn = Attention.__new__(Attention)
        attn.c = SimpleNamespace(head_dim=256, indexer_head_dim=128, context=32768, rms_norm_eps=1e-6,
                                 indexer_compress_ratio=4,
                                 rope_parameters={"rope_theta": 1000000, "partial_rotary_factor": .25})
        attn.positions = Positions(attn.c)
        attn.positions.thor_rope = True
        attn.api = SimpleNamespace(thor=True, verify_io=True)
        attn.d, attn.r, attn.j = 256, 4, 128
        attn.gains = [None] * 3 + [torch.randn(128, device="cuda")]
        attn.raw = torch.zeros(32772, 128, device="cuda", dtype=torch.bfloat16)
        attn.pool = attn.raw.new_zeros(8193, 128)
        attn.columns = attn.raw.new_zeros(128, 8320)
        # Accept three rows, then overwrite the five rejected rows and
        # finish a group that starts in the previous verification block.
        for start, n in ((0, 4096), (4096, 8), (4099, 5), (4104, 3), (4107, 1)):
            keys = torch.randn_like(attn.raw[:n])
            attn._append_groups(keys, attn.positions.ids[start:start + n])
            self.assertTrue(torch.equal(attn.pool, attn.columns[:, :len(attn.pool)].T))

    def test_append_each_alignment_and_overwrite_rejected_suffix(self):
        from attention import Positions
        from verify_io import close_groups

        torch.manual_seed(512)
        c = SimpleNamespace(rope_parameters={"rope_theta": 1000000, "partial_rotary_factor": .25},
                            head_dim=256, indexer_head_dim=128, context=135168, indexer_compress_ratio=4)
        positions = Positions(c)
        positions.thor_rope = True
        raw = torch.randn(c.context + 4, 128, dtype=torch.bfloat16, device="cuda")
        raw[-4:].zero_()
        for n in range(1, 9):
            for start in (0, 131071, 131072, 131073, 131074, c.context - n):
                pos = positions.ids[start:start + n]
                raw.index_copy_(0, pos, torch.randn_like(raw[:n]))
                end = (pos + 1) // 4
                groups = pos[::4] // 4
                groups.masked_fill_(groups >= end[-1:], c.context // 4)
                base = 4 * groups
                source = raw.view(-1, 4, 128).index_select(0, groups)
                mean = source.float().mean(1).bfloat16()
                got, ids, rows, angles = close_groups(raw, pos, positions.inv_freq)
                for actual, ref in zip((got, ids, rows, *angles),
                                       (end, groups, mean, *positions.angles(base))):
                    self.assertTrue(torch.equal(actual, ref), (n, start))

    def test_gdn_decay_and_beta_match_torch(self):
        from verify_io import gates

        torch.manual_seed(152)
        bias = torch.randn(32, device="cuda")
        rate = -torch.randn_like(bias).exp()
        for n in range(1, 9):
            ab = torch.randn(n, 64, dtype=torch.bfloat16, device="cuda") * 12
            ab[0, :8] = ab.new_tensor([-100, -20, -1, 0, 1, 19, 20, 100])
            a, b = ab.chunk(2, -1)
            decay, beta = gates(a, b, bias, rate)
            self.assertTrue(torch.equal(decay, (rate * torch.nn.functional.softplus(a.float() + bias)).exp()))
            self.assertTrue(torch.equal(beta, b.float().sigmoid()))
            self.assertTrue(decay.is_contiguous() and beta.is_contiguous())

    def test_strided_rotation_preserves_norm_and_product_rounding(self):
        torch.manual_seed(27)
        a = Attention.__new__(Attention)
        a.d = 256
        a.c = SimpleNamespace(rms_norm_eps=1e-6)
        a.api = SimpleNamespace(thor=True)
        for n in range(1, 9):
            phase = torch.rand(n, 1, 32, device="cuda") * 131072
            angles = (phase.cos().bfloat16().float(), phase.sin().bfloat16().float())
            for h, d in ((16, 256), (2, 256), (4, 128), (1, 128)):
                gain = 1 + torch.randn(d, device="cuda")
                x = torch.randn(n, h, d * 2, device="cuda", dtype=torch.bfloat16)[..., :d]
                flags = dict(index=d == 128, key=h == 1)
                a.api.verify_io = False
                ref = a._rotate(x, gain, angles, **flags)
                a.api.verify_io = True
                self.assertTrue(torch.equal(a._rotate(x, gain, angles, **flags), ref), (n, h))

    def test_strided_convolution_and_partial_rewind(self):
        torch.manual_seed(105)
        w = torch.randn(8192, 1, 4, device="cuda", dtype=torch.bfloat16)
        old = Conv(w)
        new = Conv(w, api=SimpleNamespace(thor=True, verify_io=True))
        self.assertTrue(new.verify_io)
        for n in range(1, 9):
            for accepted in (1, max(1, n // 2), n):
                x = torch.randn(n, 12288, device=w.device, dtype=w.dtype)[:, :8192]
                before, after = [], []
                self.assertTrue(torch.equal(old(x, before), new(x, after)))
                for restore in before + after:
                    restore(accepted)
                self.assertTrue(torch.equal(old.history, new.history))

    def test_expand_mask_after_partial_group(self):
        from verify_io import expand

        for n in range(1, 9):
            for start in range(2043, 2050):
                pos = torch.arange(start, start + n, device="cuda")
                end = (pos + 1) // 4
                ids = torch.arange(511, -1, -1, device=pos.device).repeat(n, 1)
                rows, live = expand(ids, pos)
                offsets = torch.arange(4, device=pos.device)
                complete = (ids[..., None] * 4 + offsets).flatten(1)
                tail = end[:, None] * 4 + offsets[:-1]
                expected = torch.cat((complete < end[:, None] * 4, tail <= pos[:, None]), 1)
                ref = torch.cat((complete, tail), 1).masked_fill(~expected, 0)
                self.assertTrue(torch.equal(expected, live))
                self.assertTrue(torch.equal(ref, rows))
