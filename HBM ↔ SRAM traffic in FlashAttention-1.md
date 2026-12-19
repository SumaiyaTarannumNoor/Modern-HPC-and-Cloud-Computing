# HBM ↔ SRAM Traffic in FlashAttention-1

**Short Answer:** You don't reload everything for each tile. K and V are loaded once per outer-loop step, while Q (along with O, ℓ, and m) is reloaded for every tile.

---

## 1. Terminology First

In our \(16 \times 16\) example, a **tile** is one \((i,j)\) pair.

Each Q, K, and V block holds 4 rows and all 16 columns:

\[
4 \times 16
\]

The score tile \(S_{ij}\) is the \(4 \times 4\) portion produced by multiplying the corresponding Q and K blocks.

---

## 2. What Moves, and When?

In the original FlashAttention-1 loop order:

- The outer loop iterates over \(j\) (K/V blocks).
- The inner loop iterates over \(i\) (Q blocks).

The data movement is as follows:

| Data | Direction | When | Times per Block |
|---|---|---|---|
| \(K_j, V_j\) | HBM → SRAM | Start of outer-loop step \(j\) | **Once** (stay in SRAM for all 4 inner steps) |
| \(Q_i\) | HBM → SRAM | Every tile \((i,j)\) | **4 times** (once per \(j\)) |
| \(O_i, \ell_i, m_i\) | HBM → SRAM | Every tile \((i,j)\) | **4 times** |
| Updated \(O_i, \ell_i, m_i\) | SRAM → HBM | Every tile \((i,j)\) | **4 times** |
| \(S_{ij}, \widetilde{P}_{ij}\) | Computed and used in SRAM | Every tile | **Never touches HBM** |

### Per-Tile Data Movement

For each tile step:

**Read:**

\[
Q_i,\ O_i,\ \ell_i,\ m_i
\]

From HBM into SRAM.

The corresponding \(K_j\) and \(V_j\) blocks are already resident in SRAM.

**Compute:**

\[
S_{ij},\ \widetilde{m},\ \widetilde{P},\ \widetilde{\ell}
\]

Then perform the merge operation and calculate the updated output \(O_i\).

All these operations happen on-chip.

**Write:**

\[
O_i,\ \ell_i,\ m_i
\]

From SRAM back to HBM.

---

## 3. Counting the Traffic for the 16×16 Example

Each Q, K, or V block contains:

\[
4 \times 16 = 64 \text{ floats}
\]

Now calculate the total data movement over the entire execution.

### 3.1 K and V

There are 4 blocks each for K and V.

Each block contains 64 floats.

Therefore:

\[
4 \times 2 \times 64 = 512 \text{ floats}
\]

**Total K/V traffic: 512 floats read.**

Each element of K and V is read exactly once, assuming the intended SRAM reuse is maintained.

### 3.2 Q

There are 4 Q blocks, each containing 64 floats.

Each Q block is loaded once for every K/V block.

Therefore:

\[
4 \times 4 \times 64 = 1024 \text{ floats}
\]

**Total Q traffic: 1024 floats read.**

Each Q block is read 4 times.

### 3.3 O

There are 4 output blocks, each containing 64 floats.

Each output block is read and written once per K/V block.

Total reads:

\[
4 \times 4 \times 64 = 1024 \text{ floats}
\]

Total writes:

\[
4 \times 4 \times 64 = 1024 \text{ floats}
\]

Therefore:

\[
1024 + 1024 = 2048 \text{ floats}
\]

**Total O traffic: 2048 floats (1024 read + 1024 written).**

### 3.4 Running Statistics: ℓ and m

Each Q block contains 4 query rows, so it has:

- 4 values of \(\ell\).
- 4 values of \(m\).

There are 4 Q blocks and 4 K/V iterations.

Each statistic is read and written for every tile.

Total reads:

\[
4 \times 4 \times 2 = 32 \text{ values}
\]

Total writes:

\[
4 \times 4 \times 2 = 32 \text{ values}
\]

**Total statistics traffic: 64 scalar values.**

This is relatively small compared with the Q and O traffic.

---

## 4. Why Are Q and O Re-read?

The reason is the loop order.

Each Q block is revisited once for every K/V block.

For example, \(Q_1\) participates in:

\[
(Q_1,K_1),\ (Q_1,K_2),\ (Q_1,K_3),\ (Q_1,K_4)
\]

Therefore, \(Q_1\) is loaded 4 times.

The running output and softmax statistics must also be preserved between these visits.

In the original FlashAttention-1 loop structure, the updated \(O_i\), \(\ell_i\), and \(m_i\) are written back to HBM after each tile step and loaded again when that Q block is revisited.

This happens because SRAM cannot necessarily hold all the required Q, K, V, and output data simultaneously.

---

## 5. Why Is This Still a Win?

In standard attention, the intermediate score and probability matrices are:

\[
S = QK^T
\]

\[
P = \operatorname{softmax}(S/\sqrt{d})
\]

Both have dimensions:

\[
N \times N
\]

The standard approach typically:

1. Writes S (\(N \times N\)) to HBM.
2. Reads S back to calculate softmax.
3. Writes P (\(N \times N\)) to HBM.
4. Reads P back to calculate \(PV\).

These \(N \times N\) memory transfers become expensive at large sequence lengths.

FlashAttention instead repeats some data movement involving Q and O, whose dimensions are:

\[
N \times d
\]

When:

\[
N \gg d
\]

The \(N \times d\) traffic is much smaller than the \(N \times N\) intermediate matrix traffic.

This is why FlashAttention can significantly reduce HBM traffic even though some Q and O data must be reloaded.

---

## 6. FlashAttention-2 Swaps the Loops

FlashAttention-2 changes the loop organization.

Instead of iterating over K/V blocks in the outer loop, it processes one Q block at a time and iterates over K/V blocks inside.

Conceptually:

```text
for each Q block i:

    Load Qᵢ

    Initialize Oᵢ, ℓᵢ, mᵢ

    for each K/V block j:

        Load Kⱼ, Vⱼ

        Calculate Sᵢⱼ
        Calculate local softmax statistics
        Merge running statistics
        Update Oᵢ

    Write Oᵢ, ℓᵢ, mᵢ to HBM
```

This changes the data reuse pattern:

- **Qᵢ is loaded once** and stays on-chip throughout the inner loop.
- **Oᵢ, ℓᵢ, mᵢ stay in registers/SRAM** across the entire inner loop.
- Updated O, ℓ, and m are written to HBM only once at the end.
- Kⱼ and Vⱼ are streamed in for each tile.

This removes repeated O/ℓ/m read-write traffic.

It is also why a CUDA implementation using one thread block per Q tile, with an inner loop over K/V blocks, follows the FA-2-style loop organization.

It is easier to organize this way while preserving the same mathematical attention computation.

---

## 7. Summary

| Data | FlashAttention-1 | FlashAttention-2 |
|---|---|---|
| Q | Loaded repeatedly | Loaded once per Q block |
| K | Loaded once per outer-loop step | Streamed through inner loop |
| V | Loaded once per outer-loop step | Streamed through inner loop |
| O | Read and written every tile | Kept on-chip and written once |
| ℓ | Read and written every tile | Kept on-chip and written once |
| m | Read and written every tile | Kept on-chip and written once |
| S | Never stored in HBM | Never stored in HBM |
| P | Never stored in HBM | Never stored in HBM |

### Key Takeaways

- **FA-1:** K and V are loaded once per outer-loop step. Q, O, ℓ, and m are loaded for every tile, while O, ℓ, and m are written back after every tile.
- **FA-2:** Q, O, ℓ, and m stay on-chip throughout the K/V loop. K and V are streamed through the inner loop.
- **Both:** S and P are computed and consumed on-chip without being materialized in HBM.

**The central idea:** FlashAttention reduces expensive HBM traffic by avoiding the storage of the full attention score and probability matrices. The loop organization determines which input and intermediate blocks can be reused in SRAM and which must be transferred repeatedly.
