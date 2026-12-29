import unittest

from learning_layer.signing import Signer, verify_signature

SEED = "9d61b87542b6541e1c0aa3f7f0b26e0744f8a838b8c9d3d208a1b2c3d4e5f601"
MESSAGE = b'{"decision":"PROMOTE","seq":1}'


class TestSigning(unittest.TestCase):
    def test_roundtrip(self):
        signer = Signer.from_seed_hex(SEED)
        signature = signer.sign(MESSAGE)
        self.assertTrue(verify_signature(signer.public_key, MESSAGE, signature))

    def test_deterministic_signatures(self):
        signer = Signer.from_seed_hex(SEED)
        self.assertEqual(signer.sign(MESSAGE), signer.sign(MESSAGE))

    def test_tampered_message_rejected(self):
        signer = Signer.from_seed_hex(SEED)
        signature = signer.sign(MESSAGE)
        self.assertFalse(verify_signature(signer.public_key, MESSAGE + b" ", signature))

    def test_tampered_signature_rejected(self):
        signer = Signer.from_seed_hex(SEED)
        signature = signer.sign(MESSAGE)
        flipped = signature[:-2] + ("00" if signature[-2:] != "00" else "01")
        self.assertFalse(verify_signature(signer.public_key, MESSAGE, flipped))

    def test_wrong_key_rejected(self):
        signature = Signer.from_seed_hex(SEED).sign(MESSAGE)
        other = Signer.generate()
        self.assertFalse(verify_signature(other.public_key, MESSAGE, signature))

    def test_stable_public_key_derivation(self):
        a = Signer.from_seed_hex(SEED)
        b = Signer.from_seed_hex(SEED)
        self.assertEqual(a.public_key, b.public_key)
        self.assertEqual(a.fingerprint, b.fingerprint)

    def test_malformed_inputs_do_not_raise(self):
        self.assertFalse(verify_signature("ed25519:zz", MESSAGE, "ed25519:00"))
        self.assertFalse(verify_signature("ed25519:" + "00" * 32, MESSAGE, "ed25519:" + "00" * 64))


if __name__ == "__main__":
    unittest.main()
