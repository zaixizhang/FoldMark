"""Evaluate presence-gated attribution on measured FoldMark decoder outputs."""

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments_revision.user_tracing_codebook.codebook import generator_polynomial


ID_BITS = 31
GENERATOR = sum(int(c) << i for i, c in enumerate(generator_polynomial()))
BIT_WEIGHTS = np.left_shift(np.uint32(1), np.arange(ID_BITS, dtype=np.uint32))


def syndrome(word):
    """Polynomial remainder in GF(2), using the repository's BCH bit order."""
    degree = GENERATOR.bit_length()
    while word.bit_length() >= degree:
        word ^= GENERATOR << (word.bit_length() - degree)
    return word


def radius_two_corrections():
    masks = [0] + [1 << i for i in range(ID_BITS)]
    masks.extend((1 << i) | (1 << j) for i in range(ID_BITS) for j in range(i))
    corrections = {syndrome(mask): mask for mask in masks}
    if len(corrections) != len(masks):
        raise ValueError("BCH generator does not uniquely correct radius-two errors")
    return corrections


def load_registry(path):
    """Read enrolled 31-bit BCH codewords and their original user IDs."""
    registry = {}
    users = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"user_id", "code_bits"}.issubset(rows.fieldnames or []):
            raise ValueError("Registry CSV requires user_id and code_bits")
        if len(rows.fieldnames) != len(set(rows.fieldnames)):
            raise ValueError("Registry CSV has duplicate column names")
        for row in rows:
            user = (row["user_id"] or "").strip()
            bits = (row["code_bits"] or "").strip()
            if not user or len(bits) != ID_BITS or set(bits) - {"0", "1"}:
                raise ValueError(f"Invalid user ID or 31-bit word on registry line {rows.line_num}")
            word = int(bits[::-1], 2)  # first character is coefficient x^0
            if syndrome(word):
                raise ValueError(f"Non-BCH codeword on registry line {rows.line_num}")
            if user in users or word in registry:
                raise ValueError(f"Duplicate user or codeword on registry line {rows.line_num}")
            users.add(user)
            registry[word] = user
    if not registry:
        raise ValueError("Registry is empty")
    return registry


def match_identifier(word, registry, corrections):
    """Return the enrolled user and Hamming distance, or abstain."""
    mask = corrections.get(syndrome(word))
    if mask is not None:
        user = registry.get(word ^ mask)
        if user is not None:
            return user, mask.bit_count()
    return None, None


def evaluate(outputs, labels, registry, threshold, id_format, writer):
    if outputs.ndim != 2 or outputs.shape[1] != 1 + ID_BITS or outputs.dtype.kind != 'f':
        raise ValueError("Decoder outputs must be a floating-point N x 32 array")
    if labels.shape != (len(outputs),) or labels.dtype.kind not in 'biu':
        raise ValueError("Labels must be a row-aligned N-element integer or boolean array")
    if not math.isfinite(threshold):
        raise ValueError("Gate threshold must be finite")
    if id_format not in ('bits', 'logits'):
        raise ValueError("Identifier format must be bits or logits")

    corrections = radius_two_corrections()
    n_null = n_pass = n_match = 0
    writer.writerow(['row_index', 'presence_score', 'decoded_bits', 'user_id', 'hamming_distance'])
    for start in range(0, len(outputs), 65536):
        block = outputs[start:start + 65536]
        batch_labels = labels[start:start + len(block)]
        if np.any((batch_labels != 0) & (batch_labels != 1)):
            raise ValueError(f"Expected labels 0 or 1 in the block starting at row {start}")
        null_rows = np.flatnonzero(batch_labels == 0)
        scores = block[null_rows, 0].astype(np.float64, copy=False)
        if not np.isfinite(scores).all():
            raise ValueError(f"Nonfinite null presence score in the block starting at row {start}")
        n_null += len(null_rows)
        passing = null_rows[scores > threshold]
        n_pass += len(passing)
        if not len(passing):
            continue

        # Decode identifiers only for null queries that actually passed the gate.
        identifiers = block[passing, 1:]
        if not np.isfinite(identifiers).all():
            raise ValueError(f"Nonfinite passing identifier in the block starting at row {start}")
        if id_format == 'bits' and np.any((identifiers != 0) & (identifiers != 1)):
            raise ValueError(f"Expected 0/1 identifier bits in the block starting at row {start}")
        words = (identifiers > 0).astype(np.uint32) @ BIT_WEIGHTS
        for row, packed in zip(passing, words):
            word = int(packed)
            user, distance = match_identifier(word, registry, corrections)
            n_match += int(user is not None)
            writer.writerow([start + int(row), float(block[row, 0]), f'{word:031b}'[::-1], user, distance])

    if not n_null:
        raise ValueError("No unwatermarked queries in input")
    return {
        'registered_users': len(registry), 'input_queries': len(outputs),
        'unwatermarked_queries': n_null, 'gate_threshold': threshold,
        'gate_passes': n_pass, 'gate_rejections': n_null - n_pass,
        'matched_unwatermarked_queries': n_match,
        'gate_pass_percent': 100 * n_pass / n_null,
        'match_percent_among_passes': 100 * n_match / n_pass if n_pass else None,
        'global_false_attribution_percent': 100 * n_match / n_null,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--outputs', type=Path, required=True, help='Measured decoder outputs, N x 32 .npy')
    p.add_argument('--labels', type=Path, required=True, help='Row-aligned .npy: 0 unwatermarked, 1 watermarked')
    p.add_argument('--registry', type=Path, required=True, help='CSV with user_id,code_bits')
    p.add_argument('--threshold', type=float, required=True, help='Frozen cutoff on output column 0')
    p.add_argument('--id-format', choices=('logits', 'bits'), required=True)
    p.add_argument('--expected-users', type=int, help='Check the registry size')
    p.add_argument('--expected-unwatermarked', type=int, help='Check the denominator')
    p.add_argument('--out', type=Path, required=True, help='New result directory')
    args = p.parse_args()
    try:
        if args.out.exists():
            raise ValueError(f"Output directory already exists: {args.out}")
        registry = load_registry(args.registry)
        if args.expected_users is not None and len(registry) != args.expected_users:
            raise ValueError(f"Expected {args.expected_users} registered users, found {len(registry)}")
        outputs = np.load(args.outputs, mmap_mode='r', allow_pickle=False)
        labels = np.load(args.labels, mmap_mode='r', allow_pickle=False)
        if not isinstance(outputs, np.ndarray) or not isinstance(labels, np.ndarray):
            raise ValueError("Both input arrays must be .npy files")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        # Publish the two reports together after all inputs and counts have been checked.
        with TemporaryDirectory(dir=args.out.parent) as tmp:
            result = Path(tmp) / 'result'
            result.mkdir()
            with (result / 'passing_queries.csv').open('w', encoding='utf-8', newline='') as stream:
                summary = evaluate(outputs, labels, registry, args.threshold, args.id_format, csv.writer(stream))
            if (args.expected_unwatermarked is not None
                    and summary['unwatermarked_queries'] != args.expected_unwatermarked):
                raise ValueError(f"Expected {args.expected_unwatermarked} unwatermarked queries, "
                                 f"found {summary['unwatermarked_queries']}")
            report = json.dumps(summary, indent=2, allow_nan=False) + '\n'
            (result / 'summary.json').write_text(report, encoding='utf-8')
            result.rename(args.out)
        print(report, end='')
    except (OSError, ValueError, EOFError, csv.Error) as exc:
        p.exit(2, f"Error: {exc}\n")


if __name__ == '__main__':
    main()
