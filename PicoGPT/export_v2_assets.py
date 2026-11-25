#!/usr/bin/env python3
"""Extract the supported nanoGPT forward graph and its local validation assets."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import tensorflow as tf

from extract_weights_enhanced import (
    analyze_and_extract_weights, generate_c_header, load_tflite_model,
)


def export(source, root):
    model_path = source / "forward.tflite"
    weights = analyze_and_extract_weights(load_tflite_model(model_path))
    if weights["token_embedding"][2].shape != (768, 64):
        raise ValueError("Expected the v2 768-token, 64-dimensional model")
    metadata = json.loads((source / "forward.json").read_text())
    expected = dict(block_size=128, vocab_size=768, n_layer=2, n_head=4,
                    n_embd=64, dropout=0.0, bias=False)
    if metadata["model_args"] != expected:
        raise ValueError("Metadata does not describe the supported v2 graph")
    tokenizer = json.loads((source / "tokenizer.json").read_text())
    if sorted(tokenizer["model"]["vocab"].values()) != list(range(768)):
        raise ValueError("Tokenizer IDs do not match the model vocabulary")
    tokens = np.fromfile(source / "input_ids.i32", dtype="<i4")
    if tokens.shape != (128,) or np.any(tokens < 0) or np.any(tokens >= 768):
        raise ValueError("Expected exactly 128 valid reference input IDs")
    interpreter = tf.lite.Interpreter(model_path=str(model_path), num_threads=1)
    interpreter.allocate_tensors()
    interpreter.set_tensor(interpreter.get_input_details()[0]["index"], tokens[None])
    interpreter.invoke()
    logits = interpreter.get_tensor(interpreter.get_output_details()[0]["index"]).reshape(-1)
    supplied = np.fromfile(source / "logits.f32", dtype="<f4")
    np.testing.assert_allclose(logits, supplied, atol=1e-4, rtol=1e-4)
    generate_c_header(weights, root / "gpt_weights_v2")
    assets = root / "model_v2"
    assets.mkdir(parents=True, exist_ok=True)
    for name in ("forward.tflite", "forward.json", "tokenizer.json", "input_ids.i32", "logits.f32"):
        shutil.copyfile(source / name, assets / name)
    header = "#ifndef GPT_V2_REFERENCE_H\n#define GPT_V2_REFERENCE_H\n"
    header += "static const int32_t reference_tokens[MAX_SEQ_LEN] = {\n"
    header += ", ".join(str(token) for token in tokens) + "\n};\n"
    header += "static const float reference_logits[VOCAB_SIZE] = {\n"
    header += ",\n".join(f"{value:.9e}f" for value in logits) + "\n};\n#endif\n"
    (assets / "reference.h").write_text(header)
    manifest = {
        "tflite_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "model_args": expected,
        "weight_bytes": sum(data.nbytes for _, _, data in weights.values()),
        "tflite_vs_supplied_max_abs_error": float(np.max(np.abs(logits - supplied))),
        "reference_top_token": int(np.argmax(logits)),
        "contract": "Unpadded context, positions start at zero; fixed TFLite input length 128.",
    }
    (assets / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    export(args.source, args.root)
