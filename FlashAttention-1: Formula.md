# FlashAttention-1: Formula and Step-by-Step Explanation

## 1. The Formula (What's Being Computed)

The standard attention operation is defined as:

\[
O = \operatorname{softmax}\left(\frac{QK^T}{\sqrt{d}}\right)V
\]

Where:

- \(Q\) (Query), \(K\) (Key), \(V\) (Value), and \(O\) (Output) are all \(N \times d\) matrices.
- \(N\) is the sequence length.
- \(d\) is the head dimension.
- \(\sqrt{d}\) is the scaling factor used to prevent excessively large attention scores.

FlashAttention computes this operation exactly, but **never writes the full \(N \times N\) attention matrix to HBM**.

It achieves this through two main ideas:

- **Tiling:** Splits Q, K, and V into smaller blocks that fit into SRAM.
- **Online Softmax:** Maintains running statistics for each query row:
  - \(m\): Running maximum.
  - \(\ell\): Running sum of exponentials.

These statistics allow the softmax result to be computed incrementally, block by block, without storing the complete attention matrix.

---

## 2. The Merge Formulas (The Core of the Algorithm)

For a new score block:

\[
S_{ij} = \frac{Q_i K_j^T}{\sqrt{d}}
\]

### 2.1 Local Statistics

First, calculate the local statistics for the current score block.

**Step 1: Calculate the row-wise maximum**

\[
\widetilde{m} = \operatorname{rowmax}(S_{ij})
\]

**Step 2: Calculate the exponentials**

\[
\widetilde{P} = \exp(S_{ij} - \widetilde{m})
\]

**Step 3: Calculate the row-wise sum**

\[
\widetilde{\ell} = \operatorname{rowsum}(\widetilde{P})
\]

### 2.2 Merge with Running Statistics

Merge the newly calculated statistics with the previously accumulated statistics.

**Step 1: Update the running maximum**

\[
m_{\text{new}} = \max(m, \widetilde{m})
\]

**Step 2: Update the running sum**

\[
\ell_{\text{new}} =
e^{m-m_{\text{new}}}\ell
+
e^{\widetilde{m}-m_{\text{new}}}\widetilde{\ell}
\]

### 2.3 Update the Output

The output is updated using:

\[
O \leftarrow \frac{1}{\ell_{\text{new}}}
\left[
\ell e^{m-m_{\text{new}}}O
+
e^{\widetilde{m}-m_{\text{new}}}\widetilde{P}V_j
\right]
\]

This update combines the previously accumulated output with the contribution from the current K/V block.

The result is equivalent to computing softmax over the complete attention matrix, but without materializing that matrix in HBM.

---

## 3. Step-by-Step Process

### 3.1 Setup

**Step 1: Determine the block sizes**

Q, K, and V initially reside in HBM.

Based on the available SRAM size \(M\), choose the block sizes:

\[
B_c = \left\lceil \frac{M}{4d} \right\rceil
\]

For K and V blocks:

\[
B_r = \min(B_c,d)
\]

For Q blocks.

**Step 2: Divide the matrices into blocks**

Split Q into:

\[
T_r = \left\lceil \frac{N}{B_r} \right\rceil
\]

blocks:

\[
Q_1, Q_2, \ldots, Q_{T_r}
\]

Similarly, split K and V into:

\[
T_c = \left\lceil \frac{N}{B_c} \right\rceil
\]

blocks:

\[
K_1, K_2, \ldots, K_{T_c}
\]

\[
V_1, V_2, \ldots, V_{T_c}
\]

**Step 3: Initialize the running variables**

Initialize the following variables in HBM:

\[
O = 0,\qquad \ell = 0,\qquad m = -\infty
\]

These variables will hold the running output, sum, and maximum.

### 3.2 Outer Loop: Iterate Over K/V Blocks

For:

\[
j = 1, 2, \ldots, T_c
\]

**Step 4: Load K and V blocks**

Load the current blocks:

\[
K_j,\ V_j
\]

From:

\[
\text{HBM} \rightarrow \text{SRAM}
\]

These blocks are reused while processing the query blocks in the inner loop.

### 3.3 Inner Loop: Iterate Over Q Blocks

For:

\[
i = 1, 2, \ldots, T_r
\]

**Step 5: Load the current query block and running statistics**

Load:

\[
Q_i,\ O_i,\ \ell_i,\ m_i
\]

From HBM into SRAM.

**Step 6: Calculate the attention scores**

Compute the current score block on-chip:

\[
S_{ij} = \frac{Q_iK_j^T}{\sqrt{d}}
\]

**Step 7: Calculate local statistics**

Calculate:

\[
\widetilde{m}_{ij} = \operatorname{rowmax}(S_{ij})
\]

\[
\widetilde{P}_{ij} =
\exp(S_{ij}-\widetilde{m}_{ij})
\]

\[
\widetilde{\ell}_{ij} =
\operatorname{rowsum}(\widetilde{P}_{ij})
\]

**Step 8: Merge the statistics**

Calculate the updated running maximum:

\[
m_{i,\text{new}} =
\max(m_i,\widetilde{m}_{ij})
\]

Then calculate the updated running sum:

\[
\ell_{i,\text{new}} =
e^{m_i-m_{i,\text{new}}}\ell_i
+
e^{\widetilde{m}_{ij}-m_{i,\text{new}}}
\widetilde{\ell}_{ij}
\]

**Step 9: Update the output**

Update the output block:

\[
O_i \leftarrow
\frac{1}{\ell_{i,\text{new}}}
\left[
\ell_i e^{m_i-m_{i,\text{new}}}O_i
+
e^{\widetilde{m}_{ij}-m_{i,\text{new}}}
\widetilde{P}_{ij}V_j
\right]
\]

**Step 10: Write the updated variables back to HBM**

Write:

\[
O_i,\quad
\ell_i \leftarrow \ell_{i,\text{new}},\quad
m_i \leftarrow m_{i,\text{new}}
\]

From:

\[
\text{SRAM} \rightarrow \text{HBM}
\]

The inner loop then proceeds to the next Q block.

Once all Q blocks have been processed, the outer loop proceeds to the next K/V block.

### 3.4 Finish

**Step 11: Return the final output**

After processing all K/V blocks, the final output \(O\) is returned.

For the backward pass, also save:

\[
L = m + \log(\ell)
\]

The score matrix \(S\) and probability matrix \(P\) are recomputed from Q, K, and V during the backward pass instead of being stored in HBM.

---

## 4. Quick Summary of the Data Flow

| Operation | Where It Happens |
|---|---|
| Load Q, K, V blocks | HBM → SRAM |
| Calculate \(S_{ij}\) | SRAM (on-chip) |
| Calculate \(\widetilde{P}_{ij}\) | SRAM (on-chip) |
| Calculate local statistics | SRAM (on-chip) |
| Merge running statistics | SRAM (on-chip) |
| Update output \(O_i\) | SRAM (on-chip) |
| Write O, \(\ell\), m | SRAM → HBM |
| Store the full \(N \times N\) S or P | **Never stored** |

---

## 5. Key Takeaways

1. **Exact Attention:** FlashAttention computes the same attention result as standard attention. It is not an approximation.
2. **Tiling:** Q, K, and V are processed in smaller blocks rather than as complete matrices.
3. **SRAM Reuse:** K and V blocks are loaded into SRAM and reused across the inner query-block loop.
4. **Online Softmax:** Running maximum and summation statistics allow attention to be calculated incrementally.
5. **Reduced HBM Traffic:** Intermediate attention matrices are never written to HBM.
6. **Reduced Memory Complexity:** The additional memory requirement for attention intermediates is reduced from \(O(N^2)\) to \(O(N)\).

The key insight is that **FlashAttention changes the order in which attention is computed, not the mathematical result**. By combining tiling with online softmax, it reduces expensive HBM accesses and makes attention more memory-efficient.
