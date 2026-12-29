import unittest

from learning_layer.jcs import canonicalize, content_hash


class TestNumbers(unittest.TestCase):
    VECTORS = [
        (0.0, "0"), (-0.0, "0"), (1.0, "1"), (-1.0, "-1"), (0.5, "0.5"),
        (100.0, "100"), (1e20, "100000000000000000000"), (1e21, "1e+21"),
        (-1e21, "-1e+21"), (1e-6, "0.000001"), (1e-7, "1e-7"), (0.002, "0.002"),
        (123.456, "123.456"), (9007199254740994.0, "9007199254740994"),
        (3.141592653589793, "3.141592653589793"), (5e-324, "5e-324"),
        (1.7976931348623157e308, "1.7976931348623157e+308"),
    ]

    def test_ecmascript_number_serialization(self):
        for value, expected in self.VECTORS:
            self.assertEqual(canonicalize(value).decode(), expected, msg=repr(value))

    def test_rejects_nan_and_infinity(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                canonicalize(bad)

    def test_rejects_unsafe_integers(self):
        canonicalize(2**53 - 1)  # boundary is fine
        with self.assertRaises(ValueError):
            canonicalize(2**53)

    def test_int_passthrough(self):
        self.assertEqual(canonicalize([0, -7, 42]), b"[0,-7,42]")


class TestStructure(unittest.TestCase):
    def test_key_sorting_and_compactness(self):
        doc = {"b": 2, "a": 1, "10": [True, None], "1": False}
        self.assertEqual(canonicalize(doc), b'{"1":false,"10":[true,null],"a":1,"b":2}')

    def test_utf16_code_unit_ordering(self):
        # Astral chars encode as surrogate pairs (0xD800..) and must sort
        # BEFORE U+FFFF — the classic JCS ordering quirk.
        doc = {"￿": 1, "\U0001f600": 2, "€": 3}
        text = canonicalize(doc).decode()
        self.assertLess(text.index("€"), text.index("\U0001f600"))
        self.assertLess(text.index("\U0001f600"), text.index("￿"))

    def test_string_escapes(self):
        self.assertEqual(canonicalize("a\tb\n"), b'"a\\tb\\n"')
        self.assertEqual(canonicalize(""), b'"\\u0001"')
        self.assertEqual(canonicalize("café"), '"café"'.encode("utf-8"))

    def test_rejects_non_string_keys(self):
        with self.assertRaises(TypeError):
            canonicalize({1: "x"})

    def test_content_hash_excludes_id_field(self):
        base = {"a": 1, "b": [2, 3]}
        with_id = dict(base, doc_id="sha256:whatever")
        self.assertEqual(content_hash(base), content_hash(with_id, exclude=("doc_id",)))
        self.assertNotEqual(content_hash(base), content_hash({"a": 1, "b": [2, 4]}))


if __name__ == "__main__":
    unittest.main()
