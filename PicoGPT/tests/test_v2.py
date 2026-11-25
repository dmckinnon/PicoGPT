"""Validate the v2 C engine against the source TFLite, including all heads."""

import math
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "model_v2"
EXECUTABLE = ROOT / "build/v2_profile"


class V2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.interpreter = tf.lite.Interpreter(
            model_path=str(ASSETS / "forward.tflite"), num_threads=1,
            experimental_preserve_all_tensors=True,
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
        )
        cls.interpreter.allocate_tensors()
        cls.input_index = cls.interpreter.get_input_details()[0]["index"]
        cls.output_index = cls.interpreter.get_output_details()[0]["index"]
        cls.tokens = np.fromfile(ASSETS / "input_ids.i32", dtype="<i4")

    def c_logits(self, tokens):
        with tempfile.TemporaryDirectory(prefix="picogpt-v2-") as directory:
            input_path = Path(directory) / "input.i32"
            output_path = Path(directory) / "output.f32"
            np.asarray(tokens, dtype="<i4").tofile(input_path)
            subprocess.run([str(EXECUTABLE), "probe", str(input_path), str(output_path)],
                           check=True, capture_output=True, text=True)
            logits = np.fromfile(output_path, dtype="<f4")
        self.assertEqual(logits.shape, (768,))
        return logits

    def tflite_logits(self, tokens):
        self.interpreter.set_tensor(self.input_index, np.asarray(tokens, dtype=np.int32)[None])
        self.interpreter.invoke()
        return self.interpreter.get_tensor(self.output_index).reshape(-1)

    def test_full_context_and_rolling_greedy(self):
        rng = np.random.default_rng(1337)
        cases = [self.tokens, np.zeros(128, dtype=np.int32),
                 *[rng.integers(0, 768, 128, dtype=np.int32) for _ in range(4)]]
        for tokens in cases:
            with self.subTest(input=tokens[:3].tolist()):
                np.testing.assert_allclose(self.c_logits(tokens), self.tflite_logits(tokens),
                                           atol=1e-4, rtol=1e-4)
        tokens = self.tokens.copy()
        generated = []
        for _ in range(8):
            c = self.c_logits(tokens)
            reference = self.tflite_logits(tokens)
            np.testing.assert_allclose(c, reference, atol=1e-4, rtol=1e-4)
            next_token = int(np.argmax(c))
            self.assertEqual(next_token, int(np.argmax(reference)))
            generated.append(next_token)
            tokens = np.append(tokens[1:], np.int32(next_token))
        self.assertEqual(generated, [504, 531, 256, 266, 266, 266, 266, 266])

    def test_short_unpadded_context(self):
        # In a causal transformer, a prefix does not depend on later tokens.
        # Read its normalized state from the fixed graph, not a padded last row.
        for length in (1, 7, 32, 64, 127):
            with self.subTest(length=length):
                self.tflite_logits(self.tokens)
                normalized = self.interpreter.get_tensor(128)[0, length - 1]
                embeddings = self.interpreter.get_tensor(28)
                reference = normalized @ embeddings.T
                np.testing.assert_allclose(self.c_logits(self.tokens[:length]), reference,
                                           atol=1e-4, rtol=1e-4)

    def test_input_errors_are_explicit(self):
        with tempfile.TemporaryDirectory(prefix="picogpt-v2-invalid-") as directory:
            input_path = Path(directory) / "input.i32"
            output_path = Path(directory) / "output.f32"
            cases = [b"", b"\x00", np.zeros(129, dtype="<i4").tobytes(),
                     np.array([-1], dtype="<i4").tobytes(),
                     np.array([768], dtype="<i4").tobytes()]
            for data in cases:
                input_path.write_bytes(data)
                run = subprocess.run([str(EXECUTABLE), "probe", str(input_path), str(output_path)],
                                     capture_output=True, text=True)
                self.assertNotEqual(run.returncode, 0)
                self.assertIn("error", (run.stdout + run.stderr).lower())
                self.assertFalse(output_path.exists())

    def test_profile_accounts_for_each_block_and_head(self):
        run = subprocess.run([str(EXECUTABLE)], check=True, capture_output=True, text=True)
        self.assertIn("Reference PASS", run.stdout)
        self.assertIn("arena_peak=327680", run.stdout)
        self.assertIn("Profile complete", run.stdout)
        for section in run.stdout.split("Profile context=")[1:]:
            rows = {}
            for line in section.splitlines():
                fields = line.split(",")
                if len(fields) == 4 and fields[0].isdigit():
                    rows[(int(fields[0]), fields[1])] = (float(fields[2]), float(fields[3]))
            for layer in (0, 1):
                for operation in ("attention_scores", "mask_softmax", "weighted_values"):
                    elapsed, calls = rows[(layer, operation)]
                    self.assertTrue(math.isfinite(elapsed) and elapsed >= 0)
                    self.assertEqual(calls, 4)
                self.assertEqual(rows[(layer, "gelu")][1], 1)
                self.assertEqual(rows[(layer, "layer_norm")][1], 2)
            self.assertEqual(rows[(2, "logits")][1], 1)


if __name__ == "__main__":
    unittest.main()
