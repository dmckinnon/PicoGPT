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


def export(source, root, small=False):
    model_path = source / ("tflite/forward.tflite" if small else "forward.tflite")
    references = source / "trace" if small else source
    weights = analyze_and_extract_weights(load_tflite_model(model_path))
    length, vocab, dim = (96, 512, 48) if small else (128, 768, 64)
    if weights["token_embedding"][2].shape != (vocab, dim):
        raise ValueError("Unexpected model embedding dimensions")
    metadata = json.loads((references / "forward.json").read_text())
    expected = dict(block_size=length, vocab_size=vocab, n_layer=2, n_head=4,
                    n_embd=dim, dropout=0.0, bias=False)
    if metadata["model_args"] != expected:
        raise ValueError("Metadata does not describe the supported v2 graph")
    tokenizer_path = source / "tflite/tokenizer.json" if small else source / "tokenizer.json"
    tokenizer = json.loads(tokenizer_path.read_text())
    if sorted(tokenizer["model"]["vocab"].values()) != list(range(vocab)):
        raise ValueError("Tokenizer IDs do not match the model vocabulary")
    tokens = np.fromfile(references / "input_ids.i32", dtype="<i4")
    if tokens.shape != (length,) or np.any(tokens < 0) or np.any(tokens >= vocab):
        raise ValueError(f"Expected exactly {length} valid reference input IDs")
    interpreter = tf.lite.Interpreter(model_path=str(model_path), num_threads=1)
    interpreter.allocate_tensors()
    interpreter.set_tensor(interpreter.get_input_details()[0]["index"], tokens[None])
    interpreter.invoke()
    logits = interpreter.get_tensor(interpreter.get_output_details()[0]["index"]).reshape(-1)
    supplied = np.fromfile(references / "logits.f32", dtype="<f4")
    np.testing.assert_allclose(logits, supplied, atol=1e-4, rtol=1e-4)
    suffix = "v2_small" if small else "v2"
    generate_c_header(weights, root / f"gpt_weights_{suffix}")
    assets = root / f"model_{suffix}"
    assets.mkdir(parents=True, exist_ok=True)
    for path in (model_path, references / "forward.json", tokenizer_path,
                 references / "input_ids.i32"):
        shutil.copyfile(path, assets / path.name)
    logits.astype("<f4").tofile(assets / "logits.f32")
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
        "extracted_constant_bytes": sum(data.nbytes for index, _, data in weights.values() if index >= 0),
        "tflite_vs_supplied_max_abs_error": float(np.max(np.abs(logits - supplied))),
        "reference_top_token": int(np.argmax(logits)),
        "contract": f"Unpadded context, positions start at zero; fixed TFLite input length {length}.",
    }
    (assets / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--small", action="store_true", help="Import the david-forward-84k export layout")
    args = parser.parse_args()
    export(args.source, args.root, args.small)
