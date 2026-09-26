import numpy as np
import torch


def pick_device(device=None):
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class MODDecoder:
    """Lockstep multi-model MOD decoding with exact per-step normaliser tracking.

    Combined per-step score s(v|h) = sum_i w_i log pi_i(v|h); the proposal is
    q(v|h) = softmax(s), and log z(h) = logsumexp_v s(v|h) accumulates into
    l_rho.  With `allowed_token_ids` set, each pi_i is renormalised over the
    allowed set (target and proposal must share the same restriction).
    """

    def __init__(self, model_names, weights, device=None, dtype=None,
                 allowed_token_ids=None, proposal_temperature=1.0):
        """proposal_temperature != 1 samples from softmax(s/tau) instead of
        softmax(s). This BREAKS the q = ptil/rho identity (lrho and logq are
        still recorded w.r.t. the tau=1 target/proposal pair, so MH over
        such rollouts is NOT exact) — use only as the Q5 practical baseline
        of sharpened uncorrected sampling."""
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device = pick_device(device)
        if dtype is None:
            dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_names[0])
        probe = self.tokenizer("The quick brown fox, 123 :: test").input_ids
        self.models = []
        vocab_sizes = []
        for name in model_names:
            from transformers import AutoTokenizer as AT
            tok = AT.from_pretrained(name)
            assert tok("The quick brown fox, 123 :: test").input_ids == probe, \
                f"tokenizer mismatch: {name}"
            try:
                m = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
            except TypeError:  # transformers<5 uses torch_dtype
                m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
            self.models.append(m.to(self.device).eval())
            vocab_sizes.append(m.config.vocab_size)
        # Superset vocabs (e.g. CodeLlama's 32016 vs Llama-2's 32000): each
        # pi_i is restricted to the common prefix and renormalised, which
        # defines the product target over the shared support.  The token
        # strings of the common prefix must match across tokenizers (checked
        # by the probe above for real text; extra ids are specials).
        self.common_vocab = min(vocab_sizes)
        if len(set(vocab_sizes)) > 1:
            print(f"vocab sizes {vocab_sizes} -> combining over common "
                  f"prefix {self.common_vocab}")
        w = np.asarray(weights, dtype=np.float64)
        assert (w >= 0).all() and abs(w.sum() - 1.0) < 1e-6, "weights must be a simplex"
        self.weights = w.tolist()
        self.proposal_temperature = float(proposal_temperature)
        self.eos_id = self.tokenizer.eos_token_id
        if allowed_token_ids is not None:
            self.allowed = torch.tensor(sorted(allowed_token_ids),
                                        dtype=torch.long, device=self.device)
        else:
            self.allowed = None

    @torch.no_grad()
    def _step(self, input_ids, pasts):
        scores = None
        new_pasts = []
        for m, w, past in zip(self.models, self.weights, pasts):
            out = m(input_ids=input_ids, past_key_values=past, use_cache=True)
            logits = out.logits[:, -1, :self.common_vocab].float()
            if self.allowed is not None:
                logits = logits[:, self.allowed]
            lp = torch.log_softmax(logits, dim=-1)
            scores = w * lp if scores is None else scores + w * lp
            new_pasts.append(out.past_key_values)
        logz = torch.logsumexp(scores, dim=-1)
        logq = scores - logz[:, None]
        return logq, logz, new_pasts

    @torch.no_grad()
    def generate(self, prompt_ids, num_rollouts, max_new_tokens, rng=None,
                 greedy=False):
        """Generate `num_rollouts` iid rollouts for one prompt.

        Returns dict of lists (per rollout): tokens (generated part only),
        lrho, logq, logptilde, length.  Sampling draws come from the numpy
        `rng` via inverse CDF, so results are device-independent.
        """
        assert greedy or rng is not None
        B = num_rollouts
        prompt = torch.tensor(prompt_ids, dtype=torch.long,
                              device=self.device).unsqueeze(0).expand(B, -1)
        pasts = [None] * len(self.models)
        step_input = prompt
        alive = torch.ones(B, dtype=torch.bool, device=self.device)
        lrho = torch.zeros(B, device=self.device)
        lq_acc = torch.zeros(B, device=self.device)
        toks = []
        for _ in range(max_new_tokens):
            logq, logz, pasts = self._step(step_input, pasts)
            if greedy:
                nxt = logq.argmax(dim=-1)
            else:
                lq_prop = logq
                if self.proposal_temperature != 1.0:
                    lq_prop = torch.log_softmax(
                        logq / self.proposal_temperature, dim=-1)
                cum = lq_prop.exp().cumsum(dim=-1)
                u = torch.tensor(rng.random(B), dtype=torch.float32,
                                 device=self.device)
                nxt = torch.searchsorted(cum, u.unsqueeze(1)).squeeze(1)
                nxt = nxt.clamp(max=logq.shape[1] - 1)
            chosen_lq = logq.gather(1, nxt.unsqueeze(1)).squeeze(1)
            if self.allowed is not None:
                tok = self.allowed[nxt]
            else:
                tok = nxt
            if self.eos_id is not None and self.allowed is None:
                tok = torch.where(alive, tok,
                                  torch.full_like(tok, self.eos_id))
            lrho = lrho + torch.where(alive, logz, torch.zeros_like(logz))
            lq_acc = lq_acc + torch.where(alive, chosen_lq,
                                          torch.zeros_like(chosen_lq))
            toks.append(tok)
            if self.eos_id is not None and self.allowed is None:
                alive = alive & (tok != self.eos_id)
                if not alive.any():
                    break
            step_input = tok.unsqueeze(1)
        toks = torch.stack(toks, dim=1).cpu().numpy()
        lrho = lrho.cpu().numpy()
        lq_acc = lq_acc.cpu().numpy()
        out = dict(tokens=[], lrho=[], logq=[], logptilde=[], length=[])
        for b in range(B):
            row = toks[b].tolist()
            if self.eos_id is not None and self.allowed is None and self.eos_id in row:
                row = row[:row.index(self.eos_id) + 1]
            out["tokens"].append(row)
            out["length"].append(len(row))
            out["lrho"].append(float(lrho[b]))
            out["logq"].append(float(lq_acc[b]))
            out["logptilde"].append(float(lq_acc[b] + lrho[b]))
        return out
