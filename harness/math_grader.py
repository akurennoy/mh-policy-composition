"""Frozen deterministic MATH answer convention; no learned judge.

The answer is the last \\boxed{...} (or \\fbox{...}) in the response. If there is
none, a final nonempty line `#### <answer>` is accepted, because the accuracy
adapter was trained on GSM8K's marker. Equivalence is Hendrycks-style string
normalisation followed by exact rational comparison; floats are never rounded.
"""
import re
from fractions import Fraction

GRADER_VERSION = 'math-grader-v1'
_KEYWORDS = ('\\boxed', '\\fbox')


def last_boxed(text):
    start = max(text.rfind(k) for k in _KEYWORDS)
    if start < 0:
        return None
    keyword = next(k for k in _KEYWORDS if text.startswith(k, start))
    rest = text[start + len(keyword):]
    if rest.startswith(' '):
        token = re.match(r' +([^\s$]+)', rest)
        return token.group(1) if token else None
    if not rest.startswith('{'):
        return None
    depth = 0
    for i, ch in enumerate(rest):
        depth += (ch == '{') - (ch == '}')
        if depth == 0:
            return rest[1:i]
    return None


def extract_answer(text):
    boxed = last_boxed(text)
    if boxed is not None:
        return (boxed, 'boxed') if boxed.strip() else (None, None)
    lines = [s.strip() for s in text.strip().split('\n') if s.strip()]
    if lines and lines[-1].startswith('#### ') and lines[-1][5:].strip():
        return lines[-1][5:].strip(), 'hash'
    return None, None


def _fix_fracs(s):
    out, i = [], 0
    while i < len(s):
        if s.startswith('\\frac', i) and i + 5 < len(s) and s[i + 5] != '{':
            args = s[i + 5:i + 7]
            if len(args) == 2:
                tail = '{%s}' % args[1] if args[1] != '{' else args[1]
                out.append('\\frac{%s}%s' % (args[0], tail))
                i += 7
                continue
        out.append(s[i])
        i += 1
    return ''.join(out)


def normalize(answer):
    s = answer.replace('\n', '').replace('\\!', '').replace('\\,', '').replace('\\;', '')
    s = s.replace('\\ ', ' ').replace('~', ' ')
    s = s.replace('tfrac', 'frac').replace('dfrac', 'frac')
    s = s.replace('\\left', '').replace('\\right', '')
    s = s.replace('^{\\circ}', '').replace('^\\circ', '')
    s = s.replace('\\$', '').replace('$', '')
    units = re.match(r'(.+?)\\(?:text|mbox|mathrm)\{\s+(?:(?:square|cubic|sq\.?)\s+)?[A-Za-z]+(?:\^\d)?\s*\}\s*$', s)
    if units:
        s = units.group(1)
    s = re.sub(r'\\(?:text|textbf|mbox|mathrm)\{([^{}]*)\}', r'\1', s)
    s = s.replace('\\%', '').replace('%', '')
    s = s.replace(' .', ' 0.').replace('{.', '{0.')
    if s.startswith('.'):
        s = '0' + s
    parts = s.split('=')
    if len(parts) == 2 and re.fullmatch(r'[A-Za-z]', parts[0].strip()):
        s = parts[1]
    s = re.sub(r'\\sqrt(\w)', r'\\sqrt{\1}', s)
    # Grouping commas only without spaces, so a list such as "1, 234" is never read as 1234.
    if re.fullmatch(r'-?\d{1,3}(,\d{3})+(\.\d+)?', s.strip()):
        s = s.replace(',', '')
    s = s.replace(' ', '')
    s = _fix_fracs(s)
    if re.fullmatch(r'-?\d+/\d+', s):
        num, den = s.lstrip('-').split('/')
        s = ('-' if s.startswith('-') else '') + '\\frac{%s}{%s}' % (num, den)
    s = s.rstrip('.')
    while s.startswith('{') and s.endswith('}') and _balanced(s[1:-1]):
        s = s[1:-1]
    return s


def _balanced(s):
    depth = 0
    for ch in s:
        depth += (ch == '{') - (ch == '}')
        if depth < 0:
            return False
    return depth == 0


def _rational(s):
    if re.fullmatch(r'-?\d+(\.\d+)?', s):
        return Fraction(s)
    frac = re.fullmatch(r'(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}', s)
    if frac and int(frac.group(3)) != 0:
        value = Fraction(int(frac.group(2)), int(frac.group(3)))
        return -value if frac.group(1) else value
    return None


def is_equiv(pred, gold):
    if not pred or gold is None:
        return False
    a, b = normalize(pred), normalize(gold)
    if not a:
        return False
    if a == b:
        return True
    ra, rb = _rational(a), _rational(b)
    return ra is not None and rb is not None and ra == rb


def grade(text, gold, token_ids, cap, termination):
    """token_ids excludes prompt/padding and includes any generated EOS."""
    if termination not in ('eos', 'cap') or not 0 <= len(token_ids) <= cap or cap <= 0:
        raise ValueError('invalid termination, cap or generated token count')
    if termination == 'cap' and len(token_ids) != cap:
        raise ValueError('cap termination requires cap generated tokens')
    if not gold:
        raise ValueError('missing MATH gold answer')
    answer, marker = extract_answer(text)
    return dict(correct=int(is_equiv(answer, gold)), invalid=answer is None, marker=marker,
                empty=not text.strip(), cap_terminated=termination == 'cap', length=len(token_ids))
