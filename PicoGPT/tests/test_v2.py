"""Validate the v2 C engine against the source TFLite, including all heads."""

import math
import os
import re
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "model_v2"
EXECUTABLE = Path(os.environ.get("V2_EXECUTABLE", str(ROOT / "build/v2_profile")))
PROBE_COMMAND = os.environ.get("V2_WEIGHT_MODE", "probe")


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
            subprocess.run([str(EXECUTABLE), PROBE_COMMAND, str(input_path), str(output_path)],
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

    def test_100_token_generation_benchmark(self):
        run = subprocess.run([str(EXECUTABLE), "generate"], check=True,
                             capture_output=True, text=True)
        actual = [int(token) for token in re.search(r"Generated IDs:([^\n]+)", run.stdout)[1].split()]
        self.assertEqual(len(actual), 100)
        context = self.tokens.copy()
        expected = []
        for _ in range(100):
            token = int(np.argmax(self.tflite_logits(context)))
            if PROBE_COMMAND != "probe":
                self.assertEqual(int(np.argmax(self.c_logits(context))), token)
            expected.append(token)
            context = np.append(context[1:], np.int32(token))
        self.assertEqual(actual, expected)
        summary = re.search(r"Generation complete: tokens=100 inference_validation_us=(\d+) "
                            r"greedy_selection_us=(\d+) total_us=(\d+)", run.stdout)
        self.assertIsNotNone(summary)
        inference, selection, total = map(int, summary.groups())
        self.assertGreater(total, 0)
        self.assertLessEqual(inference + selection, total)
        self.assertIn("rolling_window=128", run.stdout)

    def test_input_errors_are_explicit(self):
        with tempfile.TemporaryDirectory(prefix="picogpt-v2-invalid-") as directory:
            input_path = Path(directory) / "input.i32"
            output_path = Path(directory) / "output.f32"
            cases = [b"", b"\x00", np.zeros(129, dtype="<i4").tobytes(),
                     np.array([-1], dtype="<i4").tobytes(),
                     np.array([768], dtype="<i4").tobytes()]
            for data in cases:
                input_path.write_bytes(data)
                run = subprocess.run([str(EXECUTABLE), PROBE_COMMAND, str(input_path), str(output_path)],
                                     capture_output=True, text=True)
                self.assertNotEqual(run.returncode, 0)
                self.assertIn("error", (run.stdout + run.stderr).lower())
                self.assertFalse(output_path.exists())

    def test_profile_accounts_for_each_block_and_head(self):
        run = subprocess.run([str(EXECUTABLE)], check=True, capture_output=True, text=True)
        self.assertIn("Reference PASS", run.stdout)
        expected_peak = int(os.environ.get("V2_EXPECTED_PEAK", "327680"))
        self.assertIn(f"arena_peak={expected_peak}", run.stdout)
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
                if os.environ.get("V2_COPY_CALLS"):
                    self.assertEqual(rows[(layer, "weight_copy")][1],
                                     int(os.environ["V2_COPY_CALLS"]))
            self.assertEqual(rows[(2, "logits")][1], 1)

    @unittest.skipUnless(os.environ.get("V2_WEIGHT_EXPERIMENT"), "weight experiment binary only")
    def test_packed_weight_mapping(self):
        for layer in (1, 2):
            text = (ROOT / f"gpt_weights_v2/gpt_layer{layer}.h").read_text()

            def values(name):
                body = re.search(r"static const float " + name +
                                 r"(?:\[\d+\])+\s*=\s*\{(.*?)\};", text, re.S)[1]
                return np.asarray(re.findall(r"[-\d.]+e[-+]\d+(?=f)", body),
                                  dtype=np.float32)

            for direction, inner, columns in (("up", 64, 256), ("down", 256, 64)):
                name = f"layer{layer}_ffn_{direction}"
                original = values(name).reshape(inner, columns)
                expected = original.reshape(inner, columns // 4, 4).transpose(1, 0, 2)
                np.testing.assert_array_equal(values(name + "_packed"), expected.reshape(-1))

    @unittest.skipUnless(os.environ.get("V2_DMA_EXPERIMENT"), "DMA experiment binary only")
    def test_dma_profile_accounting(self):
        run = subprocess.run([str(EXECUTABLE), "dma"], check=True,
                             capture_output=True, text=True)
        sections = run.stdout.split("Copy mode: ")[1:]
        self.assertEqual(len(sections), 5)
        for mode, section in zip(("copy_sync", "copy_dma_blocking", "copy_dma_pingpong",
                                  "copy_dma_pingpong_uncached", "copy_dma_pingpong_paced"), sections):
            self.assertTrue(section.startswith(mode + " "))
            self.assertIn("Reference PASS", section)
            self.assertIn("copy_bytes_per_inference=393216 buffers=2", section)
            profiles = section.split("Profile context=")[1:]
            self.assertEqual(len(profiles), 4)
            for profile in profiles:
                total = float(re.search(r"runs=20 average_us=([\d.]+)", profile)[1])
                accounted = sum(float(value) for value in re.findall(
                    r"^[012],\w+,([\d.]+),[\d.]+$", profile, re.M))
                other = float(re.search(
                    r"^other,allocation_validation_instrumentation,([\d.]+)$", profile, re.M)[1])
                self.assertAlmostEqual(accounted + other, total, delta=0.03)
                for layer in (0, 1):
                    calls = float(re.search(
                        rf"^{layer},weight_copy,[\d.]+,([\d.]+)$", profile, re.M)[1])
                    self.assertEqual(calls, 4 if mode == "copy_sync" else 8)

    @unittest.skipUnless(os.environ.get("V2_WEIGHT_EXPERIMENT"), "weight experiment binary only")
    def test_weight_copy_accounting(self):
        run = subprocess.run([str(EXECUTABLE), "weights"], check=True,
                             capture_output=True, text=True)
        sections = run.stdout.split("Weight mode: ")[1:]
        self.assertEqual(len(sections), 4)
        for mode, section in enumerate(sections):
            self.assertIn("Reference PASS", section)
            self.assertIn("copy_bytes_per_inference=" + ("262144" if mode >= 2 else "0"), section)
            for profile in section.split("Profile context=")[1:]:
                values = re.findall(r"^[01],weight_copy,([\d.]+),([\d.]+)$", profile, re.M)
                self.assertEqual(len(values), 2 if mode >= 2 else 0)
                for elapsed, calls in values:
                    self.assertGreaterEqual(float(elapsed), 0)
                    self.assertEqual(float(calls), 2)

    @unittest.skipUnless(os.environ.get("V2_WEIGHT_EXPERIMENT"), "weight experiment binary only")
    def test_attention_staging_copy_accounting(self):
        run = subprocess.run([str(EXECUTABLE), "staging"], check=True,
                             capture_output=True, text=True)
        sections = run.stdout.split("Staging mode: ")[1:]
        self.assertEqual(len(sections), 3)
        for mode, section in enumerate(sections):
            self.assertIn("Reference PASS", section)
            self.assertIn(f"copy_bytes_per_inference={(0, 262144, 393216)[mode]}", section)
            for profile in section.split("Profile context=")[1:]:
                values = re.findall(r"^[01],weight_copy,([\d.]+),([\d.]+)$", profile, re.M)
                self.assertEqual(len(values), 2 if mode else 0)
                for elapsed, calls in values:
                    self.assertGreaterEqual(float(elapsed), 0)
                    self.assertEqual(float(calls), (0, 2, 4)[mode])

    @unittest.skipUnless(os.environ.get("V2_ATTENTION_EXPERIMENT"), "attention experiment binary only")
    def test_attention_modes_profile(self):
        run = subprocess.run([str(EXECUTABLE), "attention"], check=True,
                             capture_output=True, text=True)
        sections = run.stdout.split("Attention mode: ")[1:]
        self.assertEqual(len(sections), 4)
        for section in sections:
            self.assertIn("Reference PASS", section)
            profiles = section.split("Profile context=")[1:]
            self.assertEqual(len(profiles), 4)
            for profile in profiles:
                calls = re.findall(r"^[01],(?:attention_scores|mask_softmax),[\d.]+,([\d.]+)$",
                                   profile, re.M)
                self.assertEqual([float(value) for value in calls], [4, 4, 4, 4])


if __name__ == "__main__":
    unittest.main()
