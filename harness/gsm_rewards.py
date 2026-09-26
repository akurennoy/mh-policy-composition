"""Frozen deterministic GSM8K response convention; no learned judge.

Exactly one final nonempty line must be `#### <number>`. Earlier prose may
contain numbers, but multiple answer markers are ambiguous. Grouping commas
must be valid; fractions, exponents, units and non-finite values are rejected.
"""
import re
from decimal import Decimal

PROMPT_TEMPLATE = 'Solve the following problem. Show your solution and end with exactly one line of the form #### <numerical answer>.\n\n{question}'
NUMBER = re.compile(r'[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?\Z')


def parse_answer(text):
    if text.count('####') != 1:
        return None
    line = text.rstrip().split('\n')[-1].strip()
    if not line.startswith('#### '):
        return None
    value = line[5:].strip()
    if not NUMBER.fullmatch(value):
        return None
    return Decimal(value.replace(',', ''))


def rewards(text, gold, token_ids, max_tokens, termination):
    """token_ids excludes prompt/padding and includes any generated EOS."""
    if termination not in ('eos', 'cap') or not 0 <= len(token_ids) <= max_tokens or max_tokens <= 0:
        raise ValueError('invalid termination, cap or generated token count')
    if termination == 'cap' and len(token_ids) != max_tokens:
        raise ValueError('cap termination requires max_tokens generated tokens')
    answer, target = parse_answer(text), parse_answer(gold)
    if target is None:
        raise ValueError('malformed GSM8K gold answer')
    return dict(correct=int(answer is not None and answer == target),
                short256=int(len(token_ids) < 256),
                short=-len(token_ids)/max_tokens, length=len(token_ids),
                invalid=answer is None, empty=not text.strip(),
                cap_terminated=termination=='cap')
