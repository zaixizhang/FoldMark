# Presence-gated user tracing

This is the reference evaluator for the revised attribution rule in Reviewer 1, Comment 5. It reads measured FoldMark decoder outputs. A query reaches user-code matching only if its continuous presence score **strictly exceeds** the fixed gate threshold. Among passing queries, the evaluator assigns a user when the decoded 31-bit identifier is within Hamming distance two of that user's registered BCH(31,21,5) codeword. The minimum code distance of five makes this match unique. All other queries receive no user assignment.

## Inputs

Use the decoder outputs, row labels, registered user mapping and calibrated threshold from the run being evaluated. The threshold is in the same units as the saved presence score. Choose it on separate calibration data and keep it fixed for the test. The reported 0.4% is the **measured fraction of unwatermarked queries that passed**.

| Input | Format |
| --- | --- |
| `outputs.npy` | Floating-point NumPy array of shape `(N, 32)` from the decoder with a presence output and 31 identifier outputs. Column 0 is the presence score. Columns 1–31 are either identifier logits (`--id-format logits`, positive means bit 1) or previously decoded 0/1 values (`--id-format bits`). Include every test query, including gate rejections. |
| `labels.npy` | Integer or boolean array of shape `(N,)`, in the same row order. Use 0 for unwatermarked and 1 for watermarked. The false-attribution denominator includes all rows labeled 0. |
| `registry.csv` | UTF-8 CSV with columns `user_id,code_bits`. One row per enrolled user. `code_bits` is a 31-character binary string. Preserve leading zeros and the original assignment of codes to users. |

The first identifier column and the first character of `code_bits` both correspond to polynomial coefficient $x^0$. The evaluator uses the [repository's BCH generator polynomial](../user_tracing_codebook/codebook.py). It validates membership in the length-31 code and checks for duplicate user IDs and codewords. A syndrome lookup corrects up to two bit errors, followed by a lookup in the enrolled registry. This avoids scanning one million codes for each passing query.

## Run the evaluation

Use Python 3.10+ and NumPy 1.24+. Run the following command from the repository root with `GATE_THRESHOLD` set to the frozen cutoff for the saved scores.

```bash
python -m experiments_revision.gated_user_tracing.evaluate \
  --outputs data/outputs.npy --labels data/labels.npy \
  --registry data/registry.csv --threshold "$GATE_THRESHOLD" \
  --id-format logits --expected-users 1000000 --expected-unwatermarked 15000000 \
  --out results/gated_trace
```

The two `--expected-*` arguments check the cohort sizes. Omit them or change them for a different experiment. The evaluator reads the arrays in batches and evaluates identifier bits only for the unwatermarked queries that pass. `--out` names a new directory. Both reports are published together after the input checks succeed.

- `passing_queries.csv` contains every gate pass, identified by its zero-based input row index. It records the score, decoded identifier, matched user and Hamming distance. An empty user field denotes abstention.
- `summary.json` contains the measured counts and three percentages. The gate-pass rate and global false-attribution rate both use **all unwatermarked queries** as their denominator. The conditional match rate uses **gate passes**. When there are no gate passes, the conditional rate is `null` and the global rate is zero.

For the run described in the manuscript, 60,227 of 15,000,000 unwatermarked queries passed the gate (0.4%). Only these queries proceeded to matching against one million registered users. Of the passes, 13,761 matched a registered user. The reported global false-attribution rate was 13,761 / 15,000,000 = **0.09174%**. These are the reported reference counts. The evaluator computes its output from the supplied arrays and registry. Reproducing this particular run requires its archived inputs and threshold.
