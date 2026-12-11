#!/usr/bin/env python3
"""Export a named scaffold checkpoint as native MLX Q4G64 with bank-contiguous slices."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import tempfile
import time
from importlib.metadata import version

import mlx.core as mx

ALIGNMENT = 256
COPY_BYTES = 4 * 1024 * 1024


def digest_file(file):
    digest = hashlib.sha256()
    with file.open('rb') as stream:
        for block in iter(lambda: stream.read(COPY_BYTES), b''):
            digest.update(block)
    return digest.hexdigest()


def shapes(config):
    for key in ('vocabSize', 'hiddenSize', 'numHeads', 'numKvHeads', 'headDim', 'physicalLayers', 'loopCount', 'numExperts', 'topK', 'expertIntermediateSize', 'maxSeqLen'):
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    h, inter, loops, experts = (config[k] for k in ('hiddenSize', 'expertIntermediateSize', 'loopCount', 'numExperts'))
    if h % 64 or inter % 64 or loops < 2:
        raise ValueError('Q4G64 requires hidden/intermediate widths divisible by64 and at least2 loop banks')
    if config['numHeads'] * config['headDim'] != h or config['numHeads'] % config['numKvHeads'] or config['headDim'] % 2 or config['topK'] > min(8, experts) or experts > 32 or config['maxSeqLen'] > 512:
        raise ValueError('Invalid attention or expert dimensions')
    mode = config.get('scheduleMode', 'inkling_6_3x12_6')
    if mode != 'inkling_6_3x12_6' or config['physicalLayers'] < 4 or config['physicalLayers'] % 4:
        raise ValueError('Invalid loop schedule')
    for key in ('ropeTheta', 'rmsNormEps', 'gateSoftcap', 'upSoftcap', 'logitSoftcap'):
        value = config.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (key in ('ropeTheta', 'rmsNormEps') and value == 0):
            raise ValueError(f'Invalid {key}')
    raw = {'embed': (config['vocabSize'], h), 'bankGain': (loops - 1, h), 'finalNorm': (h,)}
    matrices = {'lmHead': (config['vocabSize'], h)}
    kv = config['numKvHeads'] * config['headDim']
    for layer in range(config['physicalLayers']):
        prefix = f'layers.{layer}.'
        raw.update({prefix + 'attnNorm': (loops, h), prefix + 'ffnNorm': (loops, h), prefix + 'convW': (loops, 4, h), prefix + 'router': (experts, h)})
        matrices.update({prefix + 'qkv': (h + 2 * kv, h), prefix + 'wo': (h, h), prefix + 'expertGateUp': (experts * 2 * inter, h), prefix + 'expertDown': (experts * h, inter)})
    return raw, matrices


class BankWriter:
    def __init__(self, file, segment):
        self.stream = file.open('wb')
        self.segment = segment

    def append(self, source, start, size):
        if size <= 0 or (self.segment is not None and size > self.segment):
            raise ValueError(f'Tensor array of {size} bytes cannot fit one {self.segment}-byte GPU bank')
        current = self.stream.tell()
        offset = (current + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
        if self.segment is not None and offset // self.segment != (offset + size - 1) // self.segment:
            offset = (offset // self.segment + 1) * self.segment
        padding = offset - current
        zeros = bytes(min(COPY_BYTES, padding))
        while padding:
            count = min(padding, len(zeros))
            self.stream.write(zeros[:count])
            padding -= count
        with source.open('rb') as data:
            data.seek(start)
            remaining = size
            while remaining:
                block = data.read(min(COPY_BYTES, remaining))
                if not block:
                    raise ValueError('Native tensor serialization ended early')
                self.stream.write(block)
                remaining -= len(block)
        return {'offset': offset, 'byteLength': size}


def serialized_ranges(file):
    # Read only the header of the temporary file written by MLX, never materialize its tensor bytes.
    with file.open('rb') as stream:
        size = struct.unpack('<Q', stream.read(8))[0]
        if size > 1024 * 1024:
            raise ValueError('Unexpected native serialization header size')
        header = json.loads(stream.read(size))
    return 8 + size, header


def export_checkpoint(checkpoint, config, out, buffer_segment_bytes=None, chunk_bytes=8 * 1024 * 1024, url='weights.bin', include_fp32_reference=False):
    checkpoint, out = Path(checkpoint), Path(out)
    if not isinstance(config, dict):
        raise ValueError('Config must be a JSON object')
    if type(include_fp32_reference) is not bool:
        raise ValueError('include_fp32_reference must be boolean')
    if buffer_segment_bytes is None:
        buffer_segment_bytes = config.get('bufferSegmentBytes')
    if type(buffer_segment_bytes) is not int or buffer_segment_bytes < 65536 or buffer_segment_bytes % ALIGNMENT:
        raise ValueError('bufferSegmentBytes must be a multiple of256 and at least65536')
    config = {**config, 'bufferSegmentBytes': buffer_segment_bytes}
    if type(chunk_bytes) is not int or not 4 <= chunk_bytes <= 32 * 1024 * 1024 or chunk_bytes % 4:
        raise ValueError('chunkBytes must be four-byte aligned and at most32MiB')
    if not isinstance(url, str) or not url.strip():
        raise ValueError('A shard URL is required')
    raw_shapes, matrix_shapes = shapes(config)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f'Output already exists: {out}')
    start = time.perf_counter()
    tensors = mx.load(str(checkpoint))
    if not isinstance(tensors, dict):
        raise ValueError('Checkpoint must contain named tensors')
    for name, shape in {**raw_shapes, **matrix_shapes}.items():
        if name not in tensors:
            raise ValueError(f'Missing tensor {name}')
        tensor = tensors[name]
        valid_shape = tuple(tensor.shape) == shape
        if name in matrix_shapes:
            valid_shape = tensor.ndim >= 2 and tensor.shape[-1] == shape[-1] and math.prod(tensor.shape[:-1]) == shape[0]
        if not valid_shape or tensor.dtype not in (mx.float16, mx.bfloat16, mx.float32):
            raise ValueError(f'{name} must have floating shape {shape}')
        sizes = [math.prod(shape) * 4] if name in raw_shapes else [math.prod(shape) // 2, math.prod(shape) // 16]
        if max(sizes) > buffer_segment_bytes:
            raise ValueError(f'{name} cannot fit a contiguous GPU bank; increase bufferSegmentBytes or provide a segmented runtime')
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.q4-export-', dir=out.parent))
    writer = None
    reference_writer = None
    try:
        writer = BankWriter(stage / 'weights.bin', buffer_segment_bytes)
        if include_fp32_reference:
            reference_writer = BankWriter(stage / 'reference-fp32.bin', None)
        reference_matrices = {}
        native = stage / 'native.safetensors'
        slices = {}
        q4_bytes = 0
        matrix_fp32_bytes = sum(math.prod(shape) * 4 for shape in matrix_shapes.values())
        fp32_bytes = matrix_fp32_bytes + sum(math.prod(shape) * 4 for shape in raw_shapes.values())
        for name in sorted([*raw_shapes, *matrix_shapes]):
            tensor = tensors[name]
            if not bool(mx.all(mx.isfinite(tensor)).item()):
                raise ValueError(f'Non-finite tensor {name}')
            if name in matrix_shapes:
                rows, cols = matrix_shapes[name]
                q, scale, bias = mx.quantize(tensor.reshape(rows, cols), group_size=64, bits=4)
                sb = scale.astype(mx.float16).view(mx.uint16).astype(mx.uint32) | (bias.astype(mx.float16).view(mx.uint16).astype(mx.uint32) << 16)
                mx.eval(q, sb)
                if not bool(mx.all(mx.isfinite(scale.astype(mx.float16)) & mx.isfinite(bias.astype(mx.float16))).item()):
                    raise ValueError(f'{name} scale/bias exceed f16 range')
                mx.save_safetensors(str(native), {'qweight': q, 'scaleBias': sb})
                data_start, header = serialized_ranges(native)
                descriptor = {'rows': rows, 'cols': cols}
                for field in ('qweight', 'scaleBias'):
                    lo, hi = header[field]['data_offsets']
                    descriptor[field] = writer.append(native, data_start + lo, hi - lo)
                    q4_bytes += hi - lo
                slices[name] = descriptor
                del q, scale, bias, sb
                if reference_writer is not None:
                    mx.save_safetensors(str(native), {'value': tensor.reshape(rows, cols).astype(mx.float32)})
                    data_start, header = serialized_ranges(native)
                    lo, hi = header['value']['data_offsets']
                    reference_matrices[name] = {'rows': rows, 'cols': cols, **reference_writer.append(native, data_start + lo, hi - lo)}
            else:
                mx.save_safetensors(str(native), {'value': tensor.astype(mx.float32)})
                data_start, header = serialized_ranges(native)
                lo, hi = header['value']['data_offsets']
                slices[name] = writer.append(native, data_start + lo, hi - lo)
        total_bytes = writer.stream.tell()
        writer.stream.close()
        writer = None
        if reference_writer is not None:
            reference_writer.stream.close()
            reference_writer = None
        native.unlink()
        manifest = {'version': 1, 'format': 'q4g64_inkling_scaffold', 'config': config, 'totalBytes': total_bytes,
                    'bufferSegmentBytes': buffer_segment_bytes, 'shardCount': math.ceil(total_bytes / buffer_segment_bytes),
                    'q4WeightBytes': q4_bytes, 'equivalentFp32Bytes': matrix_fp32_bytes,
                    'embed': slices['embed'], 'bankGain': slices['bankGain'], 'finalNorm': slices['finalNorm'], 'lmHead': slices['lmHead'],
                    'layers': [{field: slices[f'layers.{layer}.{field}'] for field in ('attnNorm', 'ffnNorm', 'convW', 'qkv', 'wo', 'router', 'expertGateUp', 'expertDown')} for layer in range(config['physicalLayers'])]}
        with (stage / 'weights.bin').open('rb') as data:
            digests = [hashlib.sha256(block).hexdigest() for block in iter(lambda: data.read(chunk_bytes), b'')]
        shard = {'url': url, 'byteLength': total_bytes, 'chunkBytes': chunk_bytes, 'sha256': digests}
        receipt = {'source_sha256': digest_file(checkpoint), 'shard_sha256': digest_file(stage / 'weights.bin'),
                   'mlx_version': version('mlx'), 'device': str(mx.default_device()), 'quantized_matrices': len(matrix_shapes),
                   'total_bytes': total_bytes, 'equivalent_fp32_bytes': fp32_bytes, 'compression_ratio_vs_fp32': fp32_bytes / total_bytes,
                   'q4_matrix_fp32_bytes': matrix_fp32_bytes, 'q4_matrix_compression_ratio': matrix_fp32_bytes / q4_bytes,
                   'export_ms': (time.perf_counter() - start) * 1000,
                   'scope': 'Named scaffold tensors, native affineQ4G64. No automatic HuggingFace architecture conversion or full-model quality claim.'}
        for file, value in [('manifest.json', manifest), ('shard.json', shard), ('receipt.json', receipt)]:
            (stage / file).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
        if include_fp32_reference:
            reference = {'version': 1, 'format': 'fp32_matrix_overlay',
                         'source_sha256': receipt['source_sha256'], 'shard_sha256': receipt['shard_sha256'],
                         'manifest_sha256': digest_file(stage / 'manifest.json'),
                         'weights_sha256': digest_file(stage / 'reference-fp32.bin'), 'matrices': reference_matrices,
                         'scope': 'Pre-quantization FP32 matrices for the same named scaffold graph. Diagnostic storage excluded from Q4 compression ratio.'}
            (stage / 'reference-fp32.json').write_text(json.dumps(reference, indent=2, allow_nan=False) + '\n')
        if out.exists() or out.is_symlink():
            raise FileExistsError(f'Output appeared during export: {out}')
        os.rename(stage, out)
        return manifest
    finally:
        if writer is not None:
            writer.stream.close()
        if reference_writer is not None:
            reference_writer.stream.close()
        if stage.exists():
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--buffer-segment-bytes', type=int)
    parser.add_argument('--chunk-bytes', type=int, default=8 * 1024 * 1024)
    parser.add_argument('--url', default='weights.bin')
    parser.add_argument('--include-fp32-reference', action='store_true', help='Also export original matrices for small-model quantization evaluation')
    args = parser.parse_args()
    try:
        manifest = export_checkpoint(args.checkpoint, json.loads(args.config.read_text()), args.out, args.buffer_segment_bytes, args.chunk_bytes, args.url, args.include_fp32_reference)
        print(json.dumps({'out': str(args.out), 'totalBytes': manifest['totalBytes'], 'shardCount': manifest['shardCount']}))
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        parser.exit(2, f'Export failed: {exc}\n')


if __name__ == '__main__':
    main()
