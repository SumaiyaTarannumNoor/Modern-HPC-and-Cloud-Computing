# FlashAttention on a 16×16 Matrix

## 1. Assumptions

- The matrix \(X\) is \(16 \times 16\), with entries \(A_{11}\) through \(A_{16,16}\).
- Each **row represents a token**, so:
  - \(N = 16\) tokens.
  - \(d = 16\) features per token.
- To keep the algebra readable, assume \(Q = K = V = X\). Real models use separate projections, as discussed earlier.
- Scaling factor:

\[
\sqrt{d} = \sqrt{16} = 4
\]

- **Block size = 4** for both Q rows and K/V rows.

Therefore:

\[
B_r = B_c = 4
\]

The number of Q blocks is:

\[
T_r = \frac{16}{4} = 4
\]

The number of K/V blocks is:

\[
T_c = \frac{16}{4} = 4
\]

---

## 2. The Blocks

Row \(r\) of X is:

\[
X_r = [A_{r1}, A_{r2}, \ldots, A_{r16}]
\]

The blocks are divided as follows:

| Block | Rows (Tokens) |
|---|---|
| Q₁, K₁, V₁ | Rows 1–4 |
| Q₂, K₂, V₂ | Rows 5–8 |
| Q₃, K₃, V₃ | Rows 9–12 |
| Q₄, K₄, V₄ | Rows 13–16 |

Each block is a \(4 \times 16\) tile.

For example:

\[
Q_1 =
\begin{bmatrix}
A_{11} & \cdots & A_{1,16} \\
A_{21} & \cdots & A_{2,16} \\
A_{31} & \cdots & A_{3,16} \\
A_{41} & \cdots & A_{4,16}
\end{bmatrix}
\]

The same row partitioning applies to K and V.

---

## 3. Score Entries

Any individual attention score is calculated as the dot product of two rows, divided by 4.

For query row \(r\) and key row \(c\):

\[
s_{rc} =
\frac{
A_{r1}A_{c1}
+
A_{r2}A_{c2}
+
\cdots
+
A_{r16}A_{c16}
}{4}
\]

A score tile is calculated as:

\[
S_{ij} = \frac{Q_iK_j^T}{4}
\]

Each score tile is a \(4 \times 4\) matrix.

For example, \(S_{11}\) contains:

\[
S_{11} =
\begin{bmatrix}
s_{11} & s_{12} & s_{13} & s_{14} \\
s_{21} & s_{22} & s_{23} & s_{24} \\
s_{31} & s_{32} & s_{33} & s_{34} \\
s_{41} & s_{42} & s_{43} & s_{44}
\end{bmatrix}
\]

The complete score matrix would be:

\[
16 \times 16 = 256 \text{ entries}
\]

However, FlashAttention only holds one \(4 \times 4\) score tile (16 entries) at a time, rather than materializing the complete score matrix in HBM.

---

## 4. Initialization (HBM)

Before execution, initialize the following variables in HBM:

\[
O = 0 \quad (16 \times 16)
\]

\[
\ell = 0 \quad (16 \text{ values})
\]

\[
m = -\infty \quad (16 \text{ values})
\]

There is one \(\ell\) and one \(m\) value for each query row.

These variables maintain the running output and online softmax statistics.

---

## 5. Execution Order

The outer loop iterates over K/V blocks \(j\), while the inner loop iterates over Q blocks \(i\).

Therefore, the total number of tile steps is:

\[
T_c \times T_r = 4 \times 4 = 16
\]

The execution order is:

```text
j = 1: Load K₁, V₁

    i = 1: Tile (Q₁, K₁)
    i = 2: Tile (Q₂, K₁)
    i = 3: Tile (Q₃, K₁)
    i = 4: Tile (Q₄, K₁)


j = 2: Load K₂, V₂

    i = 1: Tile (Q₁, K₂)
    i = 2: Tile (Q₂, K₂)
    i = 3: Tile (Q₃, K₂)
    i = 4: Tile (Q₄, K₂)


j = 3: Load K₃, V₃

    i = 1: Tile (Q₁, K₃)
    i = 2: Tile (Q₂, K₃)
    i = 3: Tile (Q₃, K₃)
    i = 4: Tile (Q₄, K₃)


j = 4: Load K₄, V₄

    i = 1: Tile (Q₁, K₄)
    i = 2: Tile (Q₂, K₄)
    i = 3: Tile (Q₃, K₄)
    i = 4: Tile (Q₄, K₄)
```

Each K/V block is loaded once for its corresponding outer-loop iteration and reused across all four Q-block iterations.

---

## 6. What Happens in One Tile Step?

Consider a generic tile \((i,j)\).

For each of the four query rows in \(Q_i\), the following operations take place.

### Step 1: Load the Current Query Block and Running State

Load:

\[
Q_i,\ O_i,\ \ell_i,\ m_i
\]

From:

\[
\text{HBM} \rightarrow \text{SRAM}
\]

The corresponding K/V blocks, \(K_j\) and \(V_j\), are already loaded in SRAM.

### Step 2: Calculate the Attention Scores

Compute:

\[
S_{ij} = \frac{Q_iK_j^T}{4}
\]

The resulting score tile has shape:

\[
4 \times 4
\]

### Step 3: Calculate Local Statistics

For each query row, calculate:

**Local maximum:**

\[
\widetilde{m} = \operatorname{rowmax}(S_{ij})
\]

**Exponentials:**

\[
\widetilde{P} = \exp(S_{ij} - \widetilde{m})
\]

**Local sum:**

\[
\widetilde{\ell} = \operatorname{rowsum}(\widetilde{P})
\]

### Step 4: Merge the Running Statistics

Calculate the new maximum:

\[
m_{\text{new}} = \max(m,\widetilde{m})
\]

Calculate the new sum:

\[
\ell_{\text{new}} =
e^{m-m_{\text{new}}}\ell
+
e^{\widetilde{m}-m_{\text{new}}}\widetilde{\ell}
\]

### Step 5: Update the Output

Update the running output:

\[
O_i \leftarrow
\frac{1}{\ell_{\text{new}}}
\left[
\ell e^{m-m_{\text{new}}}O_i
+
e^{\widetilde{m}-m_{\text{new}}}
\widetilde{P}V_j
\right]
\]

The matrix multiplication:

\[
\widetilde{P}V_j
\]

has the dimensions:

\[
(4 \times 4)(4 \times 16) = 4 \times 16
\]

Therefore, the updated output block is also \(4 \times 16\).

### Step 6: Write the Updated State Back to HBM

Write:

\[
O_i,\quad \ell_i,\quad m_i
\]

From:

\[
\text{SRAM} \rightarrow \text{HBM}
\]

The inner loop then proceeds to the next Q block.

---

## 7. Tracing Query Row 1 Across All Four Steps

Query row 1 represents the token:

\[
Q_1^{(row)} = [A_{11}, A_{12}, \ldots, A_{1,16}]
\]

It belongs to \(Q_1\), so it is processed in the following tiles:

\[
(1,1),\ (1,2),\ (1,3),\ (1,4)
\]

The progression is:

| Step | K/V Block | Scores Computed | State After |
|---|---|---|---|
| j = 1 | Tokens 1–4 | \(s_{11}, s_{12}, s_{13}, s_{14}\) | O contains the weighted contribution from tokens 1–4 |
| j = 2 | Tokens 5–8 | \(s_{15}, \ldots, s_{18}\) | O now covers tokens 1–8 |
| j = 3 | Tokens 9–12 | \(s_{19}, \ldots, s_{1,12}\) | O now covers tokens 1–12 |
| j = 4 | Tokens 13–16 | \(s_{1,13}, \ldots, s_{1,16}\) | O covers all 16 tokens |

### Understanding the First Tile

At \(j=1\), the initial statistics are:

\[
m = -\infty,\qquad \ell = 0
\]

Therefore, the first merge simply adopts the local statistics.

The initial output is calculated using only the first four key/value tokens.

### Understanding Subsequent Tiles

From \(j=2\) onward, the previous partial output is combined with the contribution from the new K/V block.

If the new block introduces a larger maximum score, the previous output and sum are rescaled by:

\[
e^{m-m_{\text{new}}}
\]

This keeps the running softmax numerically stable while allowing the result to incorporate additional tokens.

### Final Result for Query Row 1

After processing \(j=4\), row 1 of O is exactly:

\[
O_1 =
\frac{
\sum_{c=1}^{16} e^{s_{1c}-m}x_c
}{
\sum_{c=1}^{16} e^{s_{1c}-m}
}
\]

Where:

\[
x_c = V_c
\]

Since we assumed \(V=X\), this is equivalent to:

\[
O_1 =
\operatorname{softmax}
([s_{11},s_{12},\ldots,s_{1,16}])X
\]

The same process happens for query rows 2–16 through the other Q blocks.

---

## 8. Final Result

The final output matrix is:

\[
O \in \mathbb{R}^{16 \times 16}
\]

Each row \(r\) of O represents the attention output of token \(r\).

In other words, every output token is a weighted combination of all 16 rows of V, where the attention scores determine the contribution of each token.

---

## 9. Memory Comparison

| Operation | Standard Attention | FlashAttention (This Example) |
|---|---|---|
| Stores full S and P in HBM | \(16 \times 16 = 256\) entries each | **Never** |
| Largest score object in SRAM | 256 entries | 16 entries (one \(4 \times 4\) tile) |
| K/V loads from HBM | All at once | 4 blocks, once each |
| Q/O/\(\ell\)/m loads | Once | 4 times each (once per K/V block) |

A \(16 \times 16\) problem would fit entirely in SRAM, so FlashAttention would not normally be necessary for this small example.

However, the same execution pattern applies at a much larger scale.

For example, consider:

\[
N = 4096,\qquad d = 64
\]

With block sizes of 128:

\[
T_r = T_c = \frac{4096}{128} = 32
\]

The total number of tile steps becomes:

\[
32 \times 32 = 1024
\]

The full attention score matrix would contain:

\[
4096 \times 4096 = 16,777,216
\]

entries.

FlashAttention avoids materializing this entire matrix in HBM by processing smaller score tiles and maintaining the necessary running statistics.

---

## 10. Key Takeaways

1. A \(16 \times 16\) input matrix represents 16 tokens, each with 16 features.
2. Dividing the matrix into blocks of 4 produces four Q blocks and four K/V blocks.
3. Each tile operation generates a \(4 \times 4\) attention score matrix.
4. The outer loop processes K/V blocks, while the inner loop processes Q blocks.
5. K/V blocks are reused across the inner loop.
6. Online softmax maintains the running maximum and sum, allowing partial attention results to be merged.
7. The full \(16 \times 16\) attention score matrix is never materialized in HBM.
8. The final output is mathematically equivalent to standard attention.

**The central idea:** FlashAttention processes attention in smaller tiles, reuses K/V data on-chip, and incrementally updates the output. This allows it to compute exact attention without storing the full attention matrix in HBM.
