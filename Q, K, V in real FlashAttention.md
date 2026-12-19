# Q, K, V in Real FlashAttention

**Yes to both, with one clarification on the shape.**

## 1. Same Size, but Not Square

In standard self-attention, Q, K, and V each have the shape:

\[
N \times d
\]

Where:

- **N** = sequence length (number of tokens), e.g., 1024, 2048, 8192+.
- **d** = head dimension, typically 64 or 128.

So, a real example is more like \(2048 \times 64\) than \(4 \times 4\).

Usually, \(N\) is much larger than \(d\). This is why the \(N \times N\) attention score matrix is so expensive to materialize and why FlashAttention matters.

In practice, there are also two extra dimensions: **batch size** and **number of heads**.

The real tensors have the shape:

\[
(\text{batch},\ \text{heads},\ N,\ d)
\]

FlashAttention runs the algorithm independently for each (batch, head) pair, in parallel on the GPU.

**Note:** In cross-attention, Q can have a different sequence length from K and V, but K and V always have matching sequence lengths.

---

## 2. Different Values

Q, K, and V all come from the same input \(X\) (the token embeddings, with shape \(N \times d_{\text{model}}\)), but through three different **learned weight matrices**.

The projections are:

\[
Q = X \cdot W_Q
\]

\[
K = X \cdot W_K
\]

\[
V = X \cdot W_V
\]

Since \(W_Q\), \(W_K\), and \(W_V\) are different, Q, K, and V contain different values.

They also play different roles:

- **Q (Query):** What each token is looking for.
- **K (Key):** What each token offers to be matched against.
- **V (Value):** The information each token passes on if it gets attended to.

---

## 3. About the Earlier 3×3 Example

I set:

\[
Q = K = V = X
\]

in the earlier \(3 \times 3\) example purely to keep the algebra simple.

**That's not what real models do.**

With real projections, the process is:

1. Start with the input embedding matrix \(X\).
2. Compute Q using \(W_Q\).
3. Compute K using \(W_K\).
4. Compute V using \(W_V\).
5. Pass these three different matrices into FlashAttention.

In other words, the three projections require three matrix multiplications, which happen **before FlashAttention**.

The tiling and online softmax steps inside FlashAttention remain exactly the same.

---

## 4. Important Distinction: What Does FlashAttention Actually Replace?

The projection weight matrices \(W_Q\), \(W_K\), and \(W_V\) are outside FlashAttention itself.

FlashAttention only replaces the standard attention computation:

\[
\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d}}\right)V
\]

It does not replace the Q, K, and V projection operations.

**The key takeaway:** Real FlashAttention receives three already-projected, different matrices (Q, K, and V) and efficiently computes the attention output without materializing the full \(N \times N\) attention matrix in HBM.
