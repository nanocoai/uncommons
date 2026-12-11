#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Capture native Inkling logits, four feature taps and greedy future-token labels."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import time


def sha256(file):
    digest = hashlib.sha256()
    with file.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def check_weight_file(file):
    # Detect incomplete downloads before MLX can map a tensor beyond the file.
    with file.open('rb') as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError(f'Incomplete safetensors prefix: {file.name}')
        length = struct.unpack('<Q', prefix)[0]
        if not 2 <= length <= 16 * 1024 * 1024:
            raise ValueError(f'Invalid safetensors header length: {file.name}')
        raw = stream.read(length)
        if len(raw) != length:
            raise ValueError(f'Incomplete safetensors header: {file.name}')
        header = json.loads(raw)
    if not isinstance(header, dict):
        raise ValueError('Safetensors header must be an object')
    ends = []
    for name, tensor in header.items():
        if name == '__metadata__':
            continue
        offsets = tensor.get('data_offsets') if isinstance(tensor, dict) else None
        if not isinstance(offsets, list) or len(offsets) != 2 or any(type(n) is not int for n in offsets) or not 0 <= offsets[0] <= offsets[1]:
            raise ValueError(f'Invalid tensor offsets: {file.name}')
        ends.append(offsets[1])
    if not ends or 8 + length + max(ends) != file.stat().st_size:
        raise ValueError(f'Incomplete or invalid safetensors payload: {file.name}')


def capture(args):
    runtime, checkpoint, out = args.runtime_dir.resolve(), args.checkpoint_dir.resolve(), args.out
    adapter_hash = sha256(Path(__file__))
    if out.exists() or out.is_symlink():
        raise FileExistsError(f'Output already exists: {out}')
    if not (runtime / 'inkling2_mini/loader.py').is_file():
        raise ValueError('runtime-dir must contain the pinned inkling2_mini source package')
    if not 1 <= args.steps <= 128 or not 1 <= args.prefill_chunk <= 1024:
        raise ValueError('steps must be 1..128 and prefill-chunk 1..1024')
    config_file = checkpoint / 'config.json'
    config_bytes = config_file.read_bytes()
    config = json.loads(config_bytes)
    quant_file = checkpoint / 'hf_quant_config.json'
    quant_hash = sha256(quant_file) if quant_file.exists() else None
    if not isinstance(config, dict) or not isinstance(config.get('text_config'), dict):
        raise ValueError('Checkpoint config must contain a text_config object')
    text = config['text_config']
    vocab = text['vocab_size']
    if type(vocab) is not int or vocab <= 0 or not args.description.strip():
        raise ValueError('A positive vocabulary and nonempty description are required')
    token_bytes = args.tokens.read_bytes()
    prompt = json.loads(token_bytes)
    if not isinstance(prompt, list) or not prompt or any(type(t) is not int or not 0 <= t < vocab for t in prompt):
        raise ValueError('tokens must be a nonempty JSON array of integer vocabulary IDs')
    if len(prompt) + args.steps + 7 > text.get('model_max_length', text.get('max_position_embeddings', 1048576)):
        raise ValueError('Requested capture exceeds checkpoint context')
    if args.tap_visits is None:
        mtp = config.get('mtp_config') or {}
        if not isinstance(mtp, dict):
            raise ValueError('mtp_config must be an object')
        taps = mtp.get('target_layer_ids', [5, 23, 41, 48])
    else:
        taps = [int(v) for v in args.tap_visits.split(',')]
    loop = text['loop_config']
    visits = text['num_hidden_layers'] + (loop['num_passes'] - 1) * (loop['core_end'] - loop['core_start'])
    if len(taps) != 4 or len(set(taps)) != 4 or any(type(t) is not int or not 0 <= t <= visits for t in taps):
        raise ValueError('Four distinct tap visits must belong to this checkpoint schedule')
    weights = sorted(checkpoint.glob('model*.safetensors'))
    if not weights:
        raise ValueError('Checkpoint needs local model*.safetensors weights')
    for file in weights:
        check_weight_file(file)
    weight_hashes = {file.name: sha256(file) for file in weights}
    runtime_hashes = {str(file.relative_to(runtime)): sha256(file) for file in sorted((runtime / 'inkling2_mini').glob('*.py'))}
    if args.kernel_mode == 'reference':
        # Set before importing MLX: M5 float32 GEMM/attention can otherwise use TF32.
        os.environ['MLX_ENABLE_TF32'] = '0'
    sys.path.insert(0, str(runtime))
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from inkling2_mini.loader import load
    from inkling2_mini import kernels, prefill_kernels, decode_kernels, depth_kernels, moe_kernels, band_attention
    if not Path(sys.modules['inkling2_mini.loader'].__file__).resolve().is_relative_to(runtime):
        raise ValueError('Imported runtime does not match runtime-dir')
    if args.device == 'gpu' and not mx.metal.is_available():
        raise RuntimeError('Metal is required for --device gpu')
    mx.set_default_device(mx.gpu if args.device == 'gpu' else mx.cpu)
    if args.kernel_mode == 'reference':
        # The pinned optimized message-gate kernels hardcode BF16 even with float32
        # weights. Use its unfused MLX graph for numerical references on either device.
        kernels.use_kernels = lambda: False
        prefill_kernels.use_kernels = lambda: False
        decode_kernels.ENABLED = False
        depth_kernels.ENABLED = False
        moe_kernels.ENABLED = False
        band_attention.available = lambda: False
    mx.reset_peak_memory()
    t_load = time.perf_counter()
    model = load(checkpoint, verbose=False, dtype=mx.float32 if args.dtype == 'float32' else None,
                 dense_bits=args.dense_bits if args.dense_bits < 16 else None)
    if sha256(config_file) != hashlib.sha256(config_bytes).hexdigest() or (sha256(quant_file) if quant_file.exists() else None) != quant_hash:
        raise ValueError('Checkpoint configuration changed during loading')
    load_ms = (time.perf_counter() - t_load) * 1000
    lm = model.language_model
    cache = model.make_cache(kv_bits=None)
    def cache_arrays():
        return [value for _, value in tree_flatten([c.state for c in cache]) if isinstance(value, mx.array)]
    features, logits_rows, predicted, inputs, timings = [], [], [], [], []
    total = args.steps + 7
    for step in range(total):
        started = time.perf_counter()
        if step == 0:
            for offset in range(0, len(prompt), args.prefill_chunk):
                chunk = prompt[offset:offset + args.prefill_chunk]
                last = offset + len(chunk) == len(prompt)
                result = lm.model(mx.array([chunk]), cache=cache, capture=taps if last else None)
                if last:
                    hidden, tapped = result
                else:
                    mx.eval(result, cache_arrays())
            input_token = prompt[-1]
        else:
            input_token = predicted[-1]
            hidden, tapped = lm.model(mx.array([[input_token]]), cache=cache, capture=taps)
        logits = lm.logits(hidden[:, -1:])[0, 0].astype(mx.float32)
        feature = mx.concatenate([value[:, -1] for value in tapped], axis=-1)[0].astype(mx.float32)
        next_token = mx.argmax(logits)
        mx.eval(logits, feature, next_token, cache_arrays())
        token = int(next_token.item())
        timings.append((time.perf_counter() - started) * 1000)
        if not bool(mx.all(mx.isfinite(logits)).item()) or not bool(mx.all(mx.isfinite(feature)).item()):
            raise ValueError('Native reference produced non-finite outputs')
        predicted.append(token)
        if step < args.steps:
            features.append(feature)
            logits_rows.append(logits)
            inputs.append(input_token)
    labels = [predicted[i:i + 8] for i in range(args.steps)]
    if sha256(Path(__file__)) != adapter_hash:
        raise ValueError('Capture adapter changed during execution')
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.native-capture-', dir=out.parent))
    try:
        file = stage / 'capture.safetensors'
        mx.save_safetensors(str(file), {'features': mx.stack(features), 'labels': mx.array(labels, dtype=mx.uint32),
                           'logits': mx.stack(logits_rows), 'input_tokens': mx.array(inputs, dtype=mx.uint32),
                           'greedy_tokens': mx.array(predicted, dtype=mx.uint32)})
        receipt = {'version': 1, 'source': {'kind': 'captured', 'description': args.description, 'timing_backend': 'native_mlx'},
                   'adapter_sha256': adapter_hash,
                   'checkpoint_config_sha256': hashlib.sha256(config_bytes).hexdigest(), 'checkpoint_weights_sha256': weight_hashes,
                   'checkpoint_quantization_config_sha256': quant_hash,
                   'runtime_source_sha256': runtime_hashes, 'input_tokens_sha256': hashlib.sha256(token_bytes).hexdigest(),
                   'capture_sha256': sha256(file), 'device': str(mx.default_device()), 'dtype': args.dtype,
                   'kernel_mode': args.kernel_mode,
                   'mlx_enable_tf32': os.environ.get('MLX_ENABLE_TF32', 'backend_default'),
                   'dense_bits': args.dense_bits, 'kv_cache': 'unquantized', 'tap_visits': taps,
                   'prompt_tokens': len(prompt), 'captured_positions': args.steps, 'generated_tokens': total,
                   'hidden_size': text['hidden_size'], 'feature_width': 4 * text['hidden_size'], 'label_horizons': 8,
                   'loop_passes': loop['num_passes'], 'logical_visits': visits,
                   'query_width': text['num_attention_heads'] * text['head_dim'],
                   'mlx_peak_allocated_bytes': int(mx.get_peak_memory()), 'python_version': sys.version.split()[0],
                   'mlx_version': importlib.metadata.version('mlx'), 'mlx_vlm_version': importlib.metadata.version('mlx-vlm'),
                   'load_ms': load_ms, 'prefill_and_capture_ms': timings[0], 'decode_and_capture_ms': timings[1:],
                   'generation_policy': 'fixed-length greedy reference; EOS does not stop the stream',
                   'timing_scope': 'Forward, logits/four taps/cache synchronization and argmax readback; excludes loading, hashing and serialization. First call may include kernel compilation.',
                   'precision_scope': 'Backend outputs at the recorded dtype/device; no cross-backend or natural-language quality guarantee.'}
        (stage / 'receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
        if out.exists() or out.is_symlink():
            raise FileExistsError('Output appeared during capture')
        os.rename(stage, out)
        return receipt
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-dir', type=Path, required=True)
    parser.add_argument('--checkpoint-dir', type=Path, required=True)
    parser.add_argument('--tokens', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=16)
    parser.add_argument('--prefill-chunk', type=int, default=256)
    parser.add_argument('--tap-visits')
    parser.add_argument('--device', choices=['cpu', 'gpu'], default='gpu')
    parser.add_argument('--dtype', choices=['stored', 'float32'], default='stored')
    parser.add_argument('--kernel-mode', choices=['reference', 'optimized'], default='reference')
    parser.add_argument('--dense-bits', type=int, choices=[4, 6, 8, 16], default=16)
    parser.add_argument('--description', default='Native local checkpoint reference, bound to the recorded file hashes')
    args = parser.parse_args()
    try:
        receipt = capture(args)
        print(json.dumps({'out': str(args.out), 'captured_positions': receipt['captured_positions'], 'feature_width': receipt['feature_width'], 'device': receipt['device']}))
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, ImportError) as error:
        parser.exit(2, f'Capture failed: {error}\n')


if __name__ == '__main__':
    main()
