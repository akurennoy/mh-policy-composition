"""Gemma product rollouts followed by a deterministic self-readout of the final answer.

The body (the policies' own response) is sampled exactly as in GemmaProduct.generate: full
vocabulary, float64 normalisers, independent per-rollout streams, no forced tokens. Once the
body ends, by EOS or by the cap, a fixed suffix is teacher-forced after the body (the body's
EOS is scored but not fed) and the product then decodes greedily for at most `readout['cap']`
tokens or until EOS.

Neither the suffix nor the readout is scored in the target or the proposal: the readout is a
deterministic function of (prompt, body), so the sequence-level target over bodies is the
original product target and MH's acceptance ratio is unchanged. The readout exists only so
that the grader can read the policies' own final answer; it is reported separately from the
body in every record.
"""
import numpy as np
import torch

from .gemma_product import GemmaProduct

BODY, SUFFIX, READOUT, DONE = 0, 1, 2, 3
NONE = -1  # sentinel for "no token recorded at this step"


class ReadoutProduct(GemmaProduct):
    def readout_ids(self, readout):
        ids = self.tokenizer.encode(readout['suffix'], add_special_tokens=False)
        if not ids or int(readout['cap']) < 1:
            raise ValueError('Readout needs a non-empty suffix and a positive cap')
        return ids, int(readout['cap'])

    @torch.inference_mode()
    def generate(self, question, seeds, cap=512, readout=None):
        if readout is None:
            return super().generate(question, seeds, cap)
        if not seeds or cap < 1:
            raise ValueError('Empty rollout request or invalid cap')
        suffix, rcap = self.readout_ids(readout)
        batch = len(seeds)
        prompt = self.prompt_ids(question)
        pad = self.tokenizer.pad_token_id
        device = self.device
        eos_ids = torch.tensor(self.eos_ids, device=device)
        suffix_t = torch.tensor(suffix, device=device)
        uniforms = torch.tensor(np.stack([np.random.default_rng(int(seed)).random(cap) for seed in seeds]),
                                dtype=torch.float64, device=device)
        current = torch.tensor(prompt, device=device)[None, :].expand(batch, -1)
        attention = torch.ones_like(current)
        past = [None] * len(self.models)
        phase = torch.full((batch,), BODY, dtype=torch.long, device=device)
        fed = torch.zeros(batch, dtype=torch.long, device=device)      # suffix tokens fed so far
        count = torch.zeros(batch, dtype=torch.long, device=device)    # readout tokens recorded so far
        log_rho = torch.zeros(batch, dtype=torch.float64, device=device)
        log_q = torch.zeros_like(log_rho)
        log_pi = torch.zeros((batch, len(self.models)), dtype=torch.float64, device=device)
        body_tokens, tail_tokens = [], []
        for t in range(cap + len(suffix) + rcap):
            per_policy = []
            for i, model in enumerate(self.models):
                out = model(input_ids=current, attention_mask=attention, past_key_values=past[i],
                            use_cache=True, logits_to_keep=1)
                lp = torch.log_softmax(out.logits[:, -1, :].double(), dim=-1)
                if lp.shape[1] != self.vocab_size or not torch.isfinite(lp).all():
                    raise RuntimeError('Invalid full-vocabulary policy probabilities')
                per_policy.append(lp)
                past[i] = out.past_key_values
            score = sum(w * lp for w, lp in zip(self.active_weights, per_policy))
            if len(self.models) == 1:
                normaliser = torch.zeros(batch, dtype=torch.float64, device=device)
                proposal = per_policy[0]
            else:
                normaliser = torch.logsumexp(score, dim=-1)
                proposal = score - normaliser[:, None]
            sampling = phase == BODY
            if sampling.any():
                if t >= cap:
                    raise RuntimeError('A body outlived its cap')
                cdf = proposal.exp().cumsum(-1)
                # Account for the final floating-point normalisation in both q and rho.
                correction = cdf[:, -1].log()
                cdf = cdf / cdf[:, -1, None]
                chosen = torch.searchsorted(cdf.contiguous(), uniforms[:, t, None].contiguous()).squeeze(1)
                if (chosen >= self.vocab_size).any():
                    raise RuntimeError('Inverse-CDF draw outside vocabulary')
                chosen_q = proposal.gather(1, chosen[:, None]).squeeze(1) - correction
                # rho = ptilde / implemented q, including sub-ulp CDF renormalisation.
                log_rho += torch.where(sampling, normaliser + correction, 0.)
                log_q += torch.where(sampling, chosen_q, 0.)
                for i, lp in enumerate(per_policy):
                    log_pi[:, i] += torch.where(sampling, lp.gather(1, chosen[:, None]).squeeze(1), 0.)
            else:
                chosen = torch.full((batch,), pad, dtype=torch.long, device=device)
            greedy = score.argmax(-1)
            body_tokens.append(torch.where(sampling, chosen, NONE).cpu().tolist())
            # Body transitions. A sampled EOS completes the body but is never fed; a body that fills
            # the cap keeps its last sampled token as input and the suffix starts next step.
            body_eos = sampling & torch.isin(chosen, eos_ids)
            body_capped = sampling & ~body_eos & (t == cap - 1)
            phase = torch.where(body_eos | body_capped, SUFFIX, phase)
            # Suffix: a row that just ended by EOS feeds suffix[0] now; a row already in the suffix
            # phase (including a cap-ended row from the previous step) feeds its next suffix token.
            in_suffix = (phase == SUFFIX) & ~body_capped
            forced = suffix_t[fed.clamp(max=len(suffix) - 1)]
            fed = torch.where(in_suffix, fed + 1, fed)
            phase = torch.where(in_suffix & (fed == len(suffix)), READOUT, phase)
            # Readout: rows whose logits follow the complete suffix take the greedy token. A row that
            # entered READOUT this step did so through in_suffix and starts reading next step.
            reading = (phase == READOUT) & ~in_suffix
            tail_tokens.append(torch.where(in_suffix, forced, torch.where(reading, greedy, NONE)).cpu().tolist())
            count = torch.where(reading, count + 1, count)
            read_end = reading & (torch.isin(greedy, eos_ids) | (count >= rcap))
            phase = torch.where(read_end, DONE, phase)
            if not (phase < DONE).any():
                break
            nxt = torch.where(sampling & ~body_eos, chosen,
                              torch.where(in_suffix, forced, torch.where(reading & ~read_end, greedy, pad)))
            live = phase < DONE
            current = nxt[:, None]
            attention = torch.cat([attention, live.long()[:, None]], dim=1)
        if (phase < DONE).any():
            raise RuntimeError('Readout loop ended with unfinished rows')
        body = np.asarray(body_tokens, dtype=np.int64).T
        tail = np.asarray(tail_tokens, dtype=np.int64).T
        lr, lq, lpi = log_rho.cpu().numpy(), log_q.cpu().numpy(), log_pi.cpu().numpy()
        results = []
        for i in range(batch):
            ids = [tok for tok in body[i].tolist() if tok != NONE]
            if not ids or (ids[-1] not in self.eos_ids and len(ids) != cap):
                raise RuntimeError('Body neither EOS-terminated nor exactly cap tokens')
            tail_seq = [tok for tok in tail[i].tolist() if tok != NONE]
            if tail_seq[:len(suffix)] != suffix:
                raise RuntimeError('Suffix was not fed intact')
            read = tail_seq[len(suffix):]
            if not 1 <= len(read) <= rcap:
                raise RuntimeError('Readout length outside 1..cap')
            error = float(np.dot(self.active_weights, lpi[i]) - lq[i] - lr[i])
            if abs(error) > 1e-8:
                raise RuntimeError(f'Probability audit failed: {error}')
            results.append(dict(
                seed=int(seeds[i]), token_ids=ids, text=self.tokenizer.decode(ids, skip_special_tokens=True),
                termination='eos' if ids[-1] in self.eos_ids else 'cap', log_rho=float(lr[i]), log_q=float(lq[i]),
                log_pi=lpi[i].tolist(), audit_error=error,
                readout=dict(suffix=readout['suffix'], suffix_token_ids=list(suffix), cap=rcap, token_ids=read,
                             text=self.tokenizer.decode(read, skip_special_tokens=True),
                             termination='eos' if read[-1] in self.eos_ids else 'cap')))
        return results
