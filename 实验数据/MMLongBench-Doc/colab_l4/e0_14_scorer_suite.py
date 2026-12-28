"""Legacy eval is for trusted, prevalidated list gold only. Use v2 for new data."""
import ast
import json
import re
import unittest
from pathlib import Path
from unittest.mock import patch


def _norm_text(s: str) -> str:
    s = str(s).strip().lower()
    s = re.sub(r"[\"'`]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .,;:")


def _is_abstention(pred: str) -> bool:
    p = _norm_text(pred)
    return any(
        kw in p
        for kw in [
            "not answerable",
            "cannot be determined",
            "not provided",
            "not mentioned",
            "not specified",
            "no information",
            "does not contain",
            "does not provide",
            "unanswerable",
        ]
    )


def _extract_floats(s: str):
    cleaned = str(s).replace(",", "")
    return [float(m) for m in re.findall(r"-?\d+(?:\.\d+)?", cleaned)]


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def _anls(pred: str, gold: str, thresh: float = 0.5) -> float:
    a, b = _norm_text(pred), _norm_text(gold)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if b in a and len(b) >= 3:
        return 1.0
    sim = 1.0 - _levenshtein(a, b) / max(len(a), len(b))
    return sim if sim >= thresh else 0.0


def score_prediction_v1(pred: str, gold: str, fmt: str) -> float:
    g_raw = str(gold).strip()
    if g_raw.lower() == "not answerable":
        return 1.0 if _is_abstention(pred) else 0.0
    if _is_abstention(pred):
        return 0.0
    fmt_l = (fmt or "").strip().lower()
    if fmt_l in ("int", "float"):
        g_nums = _extract_floats(g_raw)
        p_nums = _extract_floats(pred)
        if not g_nums or not p_nums:
            return 0.0
        g_val = g_nums[0]
        tol = 0.01 * max(abs(g_val), 1e-6) if fmt_l == "float" else 1e-6
        for pv in p_nums:
            if abs(pv - g_val) <= tol:
                return 1.0
            if "%" in g_raw and abs(pv * 100.0 - g_val) <= tol:
                return 1.0
        return 0.0
    if fmt_l == "list":
        try:
            items = eval(g_raw)
            if not isinstance(items, list):
                items = [g_raw]
        except Exception:
            items = [x.strip() for x in g_raw.strip("[]").split(",") if x.strip()]
        if not items:
            return 0.0
        p_norm = _norm_text(pred)
        hits = 0
        for it in items:
            it_s = str(it).strip()
            it_n = _norm_text(it_s)
            if not it_n:
                continue
            if it_n in p_norm:
                hits += 1
            else:
                it_nums = _extract_floats(it_s)
                p_nums = _extract_floats(pred)
                if it_nums and any(abs(pn - it_nums[0]) <= 0.01 * max(abs(it_nums[0]), 1e-6) for pn in p_nums):
                    hits += 1
        return hits / len(items)
    return 1.0 if _anls(pred, g_raw, thresh=0.5) >= 0.8 else 0.0



is_abstention_v1 = _is_abstention

_CONTRAST = re.compile(
    r"\b(?:but|however|although|though|whereas|yet|nevertheless|nonetheless|"
    r"afterwards?|instead|even so|in contrast|on the other hand|while)\b"
)
_REFUSAL = re.compile(
    r"\b(?:not answerable|unanswerable)\b|"
    r"\b(?:answer|result|conclusion)\s*(?:is)?\s*:?\s*"
    r"(?:cannot be determined|not specified|not provided|not mentioned)\b"
)
_EMPTY = re.compile(
    r"(?:it|this|that|the answer|the document|the text|i|we|is|was|also|still|"
    r"there|are|no|not|none|nothing|unknown|unclear|unavailable|cannot|tell|"
    r"say|know|dont|do|does|either|more|information|sorry|unfortunately|why|"
    r"perhaps|maybe|so|what|about|a|an|the|and|or|to|be|sure|again|as|well)"
)


def is_abstention_v2(pred):
    if not is_abstention_v1(pred):
        return False
    p = _norm_text(pred)
    if _REFUSAL.search(p):
        return True
    # A leading concessive clause can put the answer after a comma.
    p = re.sub(r"^(?:although|though|while)\b([^,]+),", r"\1 however ", p)
    clauses = _CONTRAST.split(p)
    for clause in clauses:
        if is_abstention_v1(clause):
            continue
        if any(not _EMPTY.fullmatch(w) for w in re.findall(r"\w+", clause)):
            return False
    return True


def score_prediction_v2(pred: str, gold: str, fmt: str) -> float:
    g_raw = str(gold).strip()
    if g_raw.lower() == "not answerable":
        return float(is_abstention_v1(pred))
    if is_abstention_v2(pred):
        return 0.0
    fmt_l = (fmt or "").strip().lower()
    if fmt_l in ("int", "float"):
        g_nums = _extract_floats(g_raw)
        p_nums = _extract_floats(pred)
        if not g_nums or not p_nums:
            return 0.0
        g_val = g_nums[0]
        tol = 0.01 * max(abs(g_val), 1e-6) if fmt_l == "float" else 1e-6
        for pv in p_nums:
            if abs(pv - g_val) <= tol:
                return 1.0
            if "%" in g_raw and abs(pv * 100.0 - g_val) <= tol:
                return 1.0
        return 0.0
    if fmt_l == "list":
        try:
            items = ast.literal_eval(g_raw)
            if not isinstance(items, list):
                items = [g_raw]
        except (ValueError, SyntaxError):
            items = [x.strip() for x in g_raw.strip("[]").split(",") if x.strip()]
        if not items:
            return 0.0
        p_norm = _norm_text(pred)
        hits = 0
        for it in items:
            it_s = str(it).strip()
            it_n = _norm_text(it_s)
            if not it_n:
                continue
            if it_n in p_norm:
                hits += 1
            else:
                it_nums = _extract_floats(it_s)
                p_nums = _extract_floats(pred)
                if it_nums and any(abs(pn - it_nums[0]) <= 0.01 * max(abs(it_nums[0]), 1e-6) for pn in p_nums):
                    hits += 1
        return hits / len(items)
    return 1.0 if _anls(pred, g_raw, thresh=0.5) >= 0.8 else 0.0




class ScorerTests(unittest.TestCase):
    def check(self, pred, gold, fmt, expected):
        for scorer in (score_prediction_v1, score_prediction_v2):
            self.assertAlmostEqual(scorer(pred, gold, fmt), expected)

    def test_e03(self):
        self.check("No information.", "Not answerable", "Str", 1)
        self.check("42", "Not answerable", "Str", 0)
        self.check("Not specified, but 42", "Not answerable", "Int", 1)

    def test_contrasts(self):
        for word in ("but", "however", "although", "whereas", "yet", "nevertheless", "afterward"):
            self.assertFalse(is_abstention_v2("Not mentioned, " + word + " it was blue"))
        self.assertFalse(is_abstention_v2("Although not specified, it looks blue"))
        self.assertFalse(is_abstention_v2("Blue, but the year is not provided"))

    def test_refusals(self):
        for end in ("answer is: Not answerable.", "it is unanswerable",
                    "Therefore, the answer is **not answerable**"):
            self.assertTrue(is_abstention_v2("Not specified but blue. " + end))
        for tail in ("", "still unknown", "not provided", "I cannot tell"):
            self.assertTrue(is_abstention_v2("Not specified, however " + tail))

    def test_integer(self):
        self.check("1,234", "1234", "Int", 1)
        self.check("-42", "-42", "Int", 1)
        self.check("42", "-42", "Int", 0)
        self.check("none", "42", "Int", 0)

    def test_float(self):
        self.check("0.37", "37%", "Float", 1)
        self.check("-101", "-100", "Float", 1)
        self.check("101.01", "100", "Float", 0)
        self.check("3.14", "3.14", "Float", 1)

    def test_list_recall(self):
        self.check("pear", "['pear','lime']", "List", .5)
        self.check("lime pear", "['pear','lime']", "List", 1)
        self.check("101", "[100]", "List", 1)
        self.check("102", "[100]", "List", 0)

    def test_malformed(self):
        self.check("pear", "[pear, lime]", "List", .5)
        self.check("pear", "[]", "List", 0)

    def test_literal_safety(self):
        with patch("builtins.print") as spy:
            score_prediction_v2("", "[print(123)]", "List")
            spy.assert_not_called()

    def test_strings(self):
        self.check("YES.", "yes", "Str", 1)
        self.check("the cat", "cat", "Str", 1)
        self.check("the cat", "at", "Str", 0)
        self.check("", "", "Str", 1)
        self.check("", "cat", "Str", 0)

    def test_anls(self):
        self.assertEqual(_anls("abxx", "abcd"), .5)
        self.assertEqual(_anls("axxx", "abcd"), 0)
        self.check("abcdx", "abcde", "Str", 1)
        self.check("abcxx", "abcde", "Str", 0)

    def regression(self, rec, arm, expected, *experiments):
        for exp in experiments:
            path, = (Path(__file__).parent / "results").glob("l4_exp" + exp + ".json")
            records = json.loads(path.read_text(encoding="utf8"))["records"]
            r, = [row for row in records if row["record_idx"] == rec]
            args = r["arms"][arm]["pred"], r["gold"], r["answer_format"]
            self.assertEqual(score_prediction_v1(*args), 0)
            self.assertEqual(is_abstention_v2(args[0]), expected == 0)
            self.assertEqual(score_prediction_v2(*args), expected)

    def test_730(self):
        self.regression(730, "dense", .5, "06_multidoc_accuracy", "10b_full28_dense_t5241")

    def test_381(self):
        self.regression(381, "uniform", 1, "10_full28_k20", "10_full28_k30")

    def test_488(self):
        self.regression(488, "uniform", 0, "10_full28_k20")

    def test_828(self):
        self.regression(828, "uniform", 0, "10_full28_k20", "10_full28_k30")


if __name__ == "__main__":
    result = unittest.main(exit=False).result
    print("PASS" if result.wasSuccessful() else "FAIL", result.testsRun, "tests,",
          len(result.failures), "failures,", len(result.errors), "errors")
    raise SystemExit(int(not result.wasSuccessful()))
