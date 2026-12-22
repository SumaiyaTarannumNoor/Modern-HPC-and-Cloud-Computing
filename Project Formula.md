Per tile, per query row:

Scores: S = Q·Kⱼᵀ / √d
Local stats: m̃ = rowmax(S), P̃ = exp(S − m̃), ℓ̃ = rowsum(P̃)
Merge: m_new = max(m, m̃), ℓ_new = e^(m−m_new)·ℓ + e^(m̃−m_new)·ℓ̃
Update: O ← [ℓ·e^(m−m_new)·O + e^(m̃−m_new)·P̃Vⱼ] / ℓ_new

This is the FlashAttention-1 update from the paper.

Notebook	How the formula is written	Same math?
colab_timed	Shared-memory compute, with c_old = a·ℓ/ℓ_new and c_new = b/ℓ_new	yes
cached	Per-thread registers, tile_update inline	yes
compare	Per-thread registers, shared tile_update function used by both kernels	yes
