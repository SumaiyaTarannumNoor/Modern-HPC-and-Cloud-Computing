## FlashAttention-1: formula and step-by-step

O = softmax(QKᵀ/√d) · V, with Q, K, V, O all N×d.

FlashAttention computes this exactly, but never writes the N×N matrix to HBM. It does so with two ideas:
- Tiling: split Q, K, V into blocks small enough to fit in SRAM.
- Online softmax: keep running stats per query row, m (row max) and ℓ (sum of exponentials), so softmax can be assembled block by block.
For a new score block Sᵢⱼ = QᵢKⱼᵀ/√d:

Local stats
- m̃ = rowmax(Sᵢⱼ)
- P̃ = exp(Sᵢⱼ − m̃)
- ℓ̃ = rowsum(P̃)
Merge with running stats
- m_new = max(m, m̃)
- ℓ_new = e^(m − m_new)·ℓ + e^(m̃ − m_new)·ℓ̃
Update output
- O ← (1/ℓ_new) · [ ℓ·e^(m − m_new)·O + e^(m̃ − m_new)·P̃Vⱼ ]
Setup
1. Q, K, V sit in HBM. Choose block sizes from the SRAM size M: B_c = ⌈M/4d⌉ (for K/V) and B_r = min(B_c, d) (for Q).
2. Split Q into T_r = ⌈N/B_r⌉ blocks Q₁…Q_Tr. Split K and V into T_c = ⌈N/B_c⌉ blocks K₁…K_Tc and V₁…V_Tc.
3. Initialize in HBM: O = 0, ℓ = 0, m = −∞.
Outer loop: for j = 1 … T_c
4. Load Kⱼ, Vⱼ from HBM → SRAM.
Inner loop: for i = 1 … T_r
5. Load Qᵢ, Oᵢ, ℓᵢ, mᵢ from HBM → SRAM.
6. Compute scores on-chip: Sᵢⱼ = QᵢKⱼᵀ/√d.
7. Compute local stats: m̃ᵢⱼ, P̃ᵢⱼ, ℓ̃ᵢⱼ.
8. Merge: compute mᵢ_new and ℓᵢ_new.
9. Update Oᵢ using the output formula above.
10. Write Oᵢ, ℓᵢ ← ℓᵢ_new, mᵢ ← mᵢ_new back to HBM.
Finish
11. After all blocks, return O. (For the backward pass, also save L = m + log ℓ. S and P are recomputed from Q, K, V in SRAM instead of being stored.)
Step	Where it happens
Load Q, K, V blocks	HBM → SRAM
Sᵢⱼ, P̃ᵢⱼ, stats, merge, O update	all in SRAM (on-chip)
Write O, ℓ, m	SRAM → HBM
Full N×N S or P	never stored
The result is exact, not approximate. Only the order of computation changes, which cuts HBM traffic and drops memory from O(N²) to O(N).
