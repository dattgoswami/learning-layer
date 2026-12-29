"""The demo corpus: a frozen eval suite (12 tasks) and a training pool (10).

Tasks are real Python micro-coding tasks checked by real test execution.
Categories encode the systematic failure modes of the frozen mock model:

    pass         — the mock always solves these
    empty-input  — mock omits empty-input handling until an ``empty-input``
                   skill is promoted
    off-by-one   — mock writes boundary bugs until an ``off-by-one`` skill
                   is promoted
    unicode-nfc  — mock forgets NFC normalization; ONLY a skill with category
                   ``unicode-nfc`` fixes it (the v1 distiller hypothesizes
                   ``unicode-decode`` — a plausible but wrong fix the gate
                   must catch)
    hard         — the mock never solves these regardless of skills

Baseline arithmetic on the eval suite: 7 pass + 1 empty + 2 off-by-one +
1 unicode + 1 hard = 12 tasks, so a frozen mock scores 7/12 (58%), matching
the run-1 starting point; promoting empty-input reaches 8/12 (67%).

The ``category`` field is consumed by the mock agent and by reports. The
distiller never sees it — it works from checker failure evidence only.

All non-ASCII test data is written as explicit ``\\uXXXX`` escapes because
the NFC/NFD distinction is the point of the unicode tasks; a text editor
normalizing this file must not be able to change the corpus.
"""

from __future__ import annotations

from learning_layer.suite import make_task

EVAL_SUITE_NAME = "demo-eval-v1"
TRAIN_SUITE_NAME = "demo-train-v1"

# task name -> {"category", "correct", "buggy"} ; the mock's "frozen weights".
MOCK_SOLUTIONS: dict[str, dict] = {}

_EVAL: list[dict] = []
_TRAIN: list[dict] = []


def _task(pool, name, fn, category, prompt, cases, correct, buggy=None):
    pool.append(make_task(name, fn, category, prompt, cases))
    MOCK_SOLUTIONS[name] = {"category": category, "correct": correct, "buggy": buggy}


def _c(args, expected):
    return {"args": list(args), "expected": expected}


# --- eval suite: 7 pass -------------------------------------------------------

_task(
    _EVAL, "add", "add", "pass",
    "Write a Python function `add(a, b)` that returns the sum of two integers.",
    [_c([1, 2], 3), _c([0, 0], 0), _c([-1, 1], 0), _c([10, -20], -10), _c([100, 200], 300)],
    "def add(a, b):\n    return a + b\n",
)

_task(
    _EVAL, "is_even", "is_even", "pass",
    "Write a Python function `is_even(n)` that returns True if the integer n is even, else False.",
    [_c([0], True), _c([1], False), _c([2], True), _c([7], False), _c([-4], True)],
    "def is_even(n):\n    return n % 2 == 0\n",
)

_task(
    _EVAL, "clamp", "clamp", "pass",
    "Write a Python function `clamp(x, lo, hi)` that returns x limited to the inclusive range [lo, hi].",
    [_c([5, 0, 10], 5), _c([-5, 0, 10], 0), _c([15, 0, 10], 10), _c([0, 0, 10], 0), _c([10, 0, 10], 10)],
    "def clamp(x, lo, hi):\n    return max(lo, min(x, hi))\n",
)

_task(
    _EVAL, "count_vowels", "count_vowels", "pass",
    "Write a Python function `count_vowels(s)` that returns how many characters of s are vowels "
    "(a, e, i, o, u), case-insensitive.",
    [_c(["hello"], 2), _c(["xyz"], 0), _c(["aeiou"], 5), _c(["APPLE"], 2), _c(["rhythm"], 0)],
    'def count_vowels(s):\n    return sum(1 for ch in s.lower() if ch in "aeiou")\n',
)

_task(
    _EVAL, "fizzbuzz", "fizzbuzz", "pass",
    "Write a Python function `fizzbuzz(n)` returning 'FizzBuzz' if n is divisible by 15, "
    "'Fizz' if by 3, 'Buzz' if by 5, otherwise str(n).",
    [_c([3], "Fizz"), _c([5], "Buzz"), _c([15], "FizzBuzz"), _c([7], "7"), _c([30], "FizzBuzz")],
    'def fizzbuzz(n):\n'
    '    if n % 15 == 0:\n        return "FizzBuzz"\n'
    '    if n % 3 == 0:\n        return "Fizz"\n'
    '    if n % 5 == 0:\n        return "Buzz"\n'
    '    return str(n)\n',
)

_task(
    _EVAL, "max_of", "max_of", "pass",
    "Write a Python function `max_of(xs)` that returns the largest element of the non-empty list xs.",
    [_c([[1, 2, 3]], 3), _c([[5]], 5), _c([[-1, -5]], -1), _c([[2, 9, 4]], 9), _c([[0, 0]], 0)],
    "def max_of(xs):\n    return max(xs)\n",
)

_task(
    _EVAL, "repeat_str", "repeat_str", "pass",
    "Write a Python function `repeat_str(s, k)` that returns s repeated k times (k >= 0).",
    [_c(["ab", 3], "ababab"), _c(["x", 0], ""), _c(["q", 1], "q"), _c(["ab", 2], "abab"), _c(["z", 4], "zzzz")],
    "def repeat_str(s, k):\n    return s * k\n",
)

# --- eval suite: failure categories ------------------------------------------

_task(
    _EVAL, "safe_head", "safe_head", "empty-input",
    "Write a Python function `safe_head(xs)` that returns the first element of the list xs, "
    "or None if xs is empty.",
    [_c([[1, 2, 3]], 1), _c([[5]], 5), _c([[]], None), _c([["a", "b"]], "a"), _c([[0]], 0)],
    "def safe_head(xs):\n    if not xs:\n        return None\n    return xs[0]\n",
    "def safe_head(xs):\n    return xs[0]\n",
)

_task(
    _EVAL, "last_n", "last_n", "off-by-one",
    "Write a Python function `last_n(xs, n)` that returns a list of the last n elements of xs. "
    "If n is 0 it must return []. If n exceeds len(xs), return a copy of the whole list.",
    [_c([[1, 2, 3], 2], [2, 3]), _c([[1, 2, 3], 0], []), _c([[1, 2], 5], [1, 2]),
     _c([[4, 5, 6], 3], [4, 5, 6]), _c([[1], 1], [1])],
    "def last_n(xs, n):\n    if n <= 0:\n        return []\n    return list(xs[-n:])\n",
    "def last_n(xs, n):\n    return xs[-n:]\n",
)

_task(
    _EVAL, "inclusive_range", "inclusive_range", "off-by-one",
    "Write a Python function `inclusive_range(a, b)` that returns the list of integers from a "
    "to b inclusive (a <= b is guaranteed).",
    [_c([1, 3], [1, 2, 3]), _c([0, 0], [0]), _c([2, 5], [2, 3, 4, 5]),
     _c([-1, 1], [-1, 0, 1]), _c([7, 7], [7])],
    "def inclusive_range(a, b):\n    return list(range(a, b + 1))\n",
    "def inclusive_range(a, b):\n    return list(range(a, b))\n",
)

_task(
    _EVAL, "visual_len", "visual_len", "unicode-nfc",
    "Write a Python function `visual_len(s)` that returns the number of characters in s after "
    "Unicode NFC normalization. Input may arrive decomposed (NFD): 'e' followed by a combining "
    "acute accent must count as one character.",
    [
        _c(["cafe"], 4),
        _c(["café"], 4),          # NFC: 4 codepoints
        _c(["café"], 4),         # NFD: 5 codepoints, 4 after NFC
        _c(["naïve"], 5),
        _c(["日本"], 2),
    ],
    'import unicodedata\n\ndef visual_len(s):\n    return len(unicodedata.normalize("NFC", s))\n',
    "def visual_len(s):\n    return len(s)\n",
)

_task(
    _EVAL, "edit_distance", "edit_distance", "hard",
    "Write a Python function `edit_distance(a, b)` returning the Levenshtein distance between "
    "strings a and b (insert, delete, substitute each cost 1).",
    [_c(["kitten", "sitting"], 3), _c(["", "abc"], 3), _c(["abc", "abc"], 0),
     _c(["flaw", "lawn"], 2), _c(["intention", "execution"], 5)],
    "def edit_distance(a, b):\n"
    "    m, n = len(a), len(b)\n"
    "    prev = list(range(n + 1))\n"
    "    for i in range(1, m + 1):\n"
    "        cur = [i] + [0] * n\n"
    "        for j in range(1, n + 1):\n"
    "            cost = 0 if a[i - 1] == b[j - 1] else 1\n"
    "            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)\n"
    "        prev = cur\n"
    "    return prev[n]\n",
    "def edit_distance(a, b):\n    return abs(len(a) - len(b))\n",
)

# --- training pool ------------------------------------------------------------

_task(
    _TRAIN, "safe_tail", "safe_tail", "empty-input",
    "Write a Python function `safe_tail(xs)` that returns the last element of the list xs, "
    "or None if xs is empty.",
    [_c([[1, 2, 3]], 3), _c([[]], None), _c([[7]], 7), _c([["x"]], "x"), _c([[1, 2]], 2)],
    "def safe_tail(xs):\n    if not xs:\n        return None\n    return xs[-1]\n",
    "def safe_tail(xs):\n    return xs[-1]\n",
)

_task(
    _TRAIN, "first_word", "first_word", "empty-input",
    "Write a Python function `first_word(s)` that returns the first whitespace-separated word "
    "of s, or '' if s is empty or all whitespace.",
    [_c(["hello world"], "hello"), _c([""], ""), _c(["one"], "one"), _c(["a b c"], "a"), _c(["  "], "")],
    'def first_word(s):\n    parts = s.split()\n    return parts[0] if parts else ""\n',
    "def first_word(s):\n    return s.split()[0]\n",
)

_task(
    _TRAIN, "min_or_default", "min_or_default", "empty-input",
    "Write a Python function `min_or_default(xs, default)` that returns the smallest element "
    "of xs, or default if xs is empty.",
    [_c([[3, 1, 2], 0], 1), _c([[], 9], 9), _c([[5], 0], 5), _c([[], -1], -1), _c([[2, 2], 0], 2)],
    "def min_or_default(xs, default):\n    if not xs:\n        return default\n    return min(xs)\n",
    "def min_or_default(xs, default):\n    return min(xs)\n",
)

_task(
    _TRAIN, "drop_last", "drop_last", "off-by-one",
    "Write a Python function `drop_last(xs, n)` that returns xs without its last n elements "
    "(n=0 returns a copy of xs; n <= len(xs) is guaranteed).",
    [_c([[1, 2, 3], 1], [1, 2]), _c([[1, 2, 3], 0], [1, 2, 3]), _c([[1, 2], 2], []),
     _c([[5, 6, 7], 2], [5]), _c([[1], 0], [1])],
    "def drop_last(xs, n):\n    if n <= 0:\n        return list(xs)\n    return list(xs[:len(xs) - n])\n",
    "def drop_last(xs, n):\n    return xs[:-n]\n",
)

_task(
    _TRAIN, "countdown", "countdown", "off-by-one",
    "Write a Python function `countdown(a, b)` that returns the list of integers from a down "
    "to b inclusive (a >= b is guaranteed).",
    [_c([5, 3], [5, 4, 3]), _c([3, 3], [3]), _c([2, 0], [2, 1, 0]), _c([9, 8], [9, 8]), _c([1, 1], [1])],
    "def countdown(a, b):\n    return list(range(a, b - 1, -1))\n",
    "def countdown(a, b):\n    return list(range(a, b, -1))\n",
)

_task(
    _TRAIN, "text_width", "text_width", "unicode-nfc",
    "Write a Python function `text_width(s)` that returns the number of characters in s after "
    "Unicode NFC normalization (decomposed NFD input must not overcount).",
    [
        _c(["über"], 4),          # NFC
        _c(["über"], 4),         # NFD: 5 codepoints, 4 after NFC
        _c(["abc"], 3),
        _c(["noél"], 4),         # NFD
        _c(["ok"], 2),
    ],
    'import unicodedata\n\ndef text_width(s):\n    return len(unicodedata.normalize("NFC", s))\n',
    "def text_width(s):\n    return len(s)\n",
)

_task(
    _TRAIN, "same_text", "same_text", "unicode-nfc",
    "Write a Python function `same_text(a, b)` that returns True if a and b are the same text "
    "after Unicode NFC normalization, else False.",
    [
        _c(["café", "café"], True),   # NFC vs NFD, same text
        _c(["abc", "abc"], True),
        _c(["a", "b"], False),
        _c(["ü", "ü"], True),         # NFD vs NFC
        _c(["x", "x "], False),
    ],
    'import unicodedata\n\ndef same_text(a, b):\n'
    '    return unicodedata.normalize("NFC", a) == unicodedata.normalize("NFC", b)\n',
    "def same_text(a, b):\n    return a == b\n",
)

_task(
    _TRAIN, "lcs_len", "lcs_len", "hard",
    "Write a Python function `lcs_len(a, b)` returning the length of the longest common "
    "subsequence of strings a and b.",
    [_c(["abcde", "ace"], 3), _c(["abc", "def"], 0), _c(["aa", "aa"], 2),
     _c(["abcbdab", "bdcaba"], 4), _c(["", "x"], 0)],
    "def lcs_len(a, b):\n"
    "    m, n = len(a), len(b)\n"
    "    prev = [0] * (n + 1)\n"
    "    for i in range(1, m + 1):\n"
    "        cur = [0] * (n + 1)\n"
    "        for j in range(1, n + 1):\n"
    "            if a[i - 1] == b[j - 1]:\n"
    "                cur[j] = prev[j - 1] + 1\n"
    "            else:\n"
    "                cur[j] = max(prev[j], cur[j - 1])\n"
    "        prev = cur\n"
    "    return prev[n]\n",
    "def lcs_len(a, b):\n    return len(set(a) & set(b))\n",
)

_task(
    _TRAIN, "sub", "sub", "pass",
    "Write a Python function `sub(a, b)` that returns a minus b.",
    [_c([5, 3], 2), _c([0, 0], 0), _c([3, 5], -2), _c([10, 4], 6), _c([-2, -3], 1)],
    "def sub(a, b):\n    return a - b\n",
)

_task(
    _TRAIN, "title_first", "title_first", "pass",
    "Write a Python function `title_first(s)` that returns s with its first character "
    "uppercased and the rest unchanged (s is non-empty).",
    [_c(["hello"], "Hello"), _c(["a b"], "A b"), _c(["Test"], "Test"), _c(["zz"], "Zz"), _c(["Q"], "Q")],
    "def title_first(s):\n    return s[:1].upper() + s[1:]\n",
)


# --- unicode case data, rebuilt programmatically -----------------------------
# The NFC/NFD distinction IS the test. Composing the strings with chr() keeps
# this file pure ASCII so no editor, tokenizer, or transport layer can
# silently renormalize the corpus. These assignments override the literals
# used in the _task() calls above.

_ACUTE = chr(0x0301)   # combining acute accent
_DIAER = chr(0x0308)   # combining diaeresis
_E_ACUTE = chr(0xE9)   # precomposed e-acute (NFC)
_I_DIAER = chr(0xEF)   # precomposed i-diaeresis (NFC)
_U_DIAER = chr(0xFC)   # precomposed u-diaeresis (NFC)

assert len("cafe" + _ACUTE) == 5 and len("caf" + _E_ACUTE) == 4


def _set_cases(pool: list[dict], name: str, cases: list[dict]) -> None:
    for t in pool:
        if t["task_id"] == name:
            t["cases"] = cases
            return
    raise KeyError(name)


_set_cases(_EVAL, "visual_len", [
    _c(["cafe"], 4),
    _c(["caf" + _E_ACUTE], 4),            # NFC: 4 codepoints
    _c(["cafe" + _ACUTE], 4),             # NFD: 5 codepoints, 4 after NFC
    _c(["na" + _I_DIAER + "ve"], 5),
    _c([chr(0x65E5) + chr(0x672C)], 2),   # CJK: "Japan"
])

_set_cases(_TRAIN, "text_width", [
    _c([_U_DIAER + "ber"], 4),            # NFC
    _c(["u" + _DIAER + "ber"], 4),        # NFD: 5 codepoints, 4 after NFC
    _c(["abc"], 3),
    _c(["noe" + _ACUTE + "l"], 4),        # NFD
    _c(["ok"], 2),
])

_set_cases(_TRAIN, "same_text", [
    _c(["caf" + _E_ACUTE, "cafe" + _ACUTE], True),   # NFC vs NFD, same text
    _c(["abc", "abc"], True),
    _c(["a", "b"], False),
    _c(["u" + _DIAER, _U_DIAER], True),              # NFD vs NFC
    _c(["x", "x "], False),
])


def eval_tasks() -> list[dict]:
    return [dict(t) for t in _EVAL]


def train_tasks() -> list[dict]:
    return [dict(t) for t in _TRAIN]
