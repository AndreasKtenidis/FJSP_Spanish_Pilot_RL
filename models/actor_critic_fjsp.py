import torch
import torch.nn as nn
from FJSP_Spanish_Pilot.models.hetero_fjsp_gat import HeteroGATv2FJSP

class ActorCriticFJSP(nn.Module):
    def __init__(self, in_dims, hidden_dim=128, gnn_out=64, heads=4, dropout=0.1, pair_d=128):
        super().__init__()
        # GNN: returns dict with out embeddings per type, dim X out_dim=gnn_out
        self.gnn = HeteroGATv2FJSP(in_dims, hidden_dim, gnn_out, heads=heads, dropout=dropout)

        # Actor projections 
        self.op_proj   = nn.Linear(gnn_out, pair_d)
        self.slot_proj = nn.Linear(gnn_out, pair_d)
        self.W = nn.Parameter(torch.randn(pair_d, pair_d) * 0.02)  # bilinear

        # Critic:  pooled (op, slot) from GNN out-embeddings
        self.v_head = nn.Sequential(
            nn.Linear(2 * gnn_out, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )

    @staticmethod
    def _ensure_batch_dict(x_dict, batch_dict):
        if batch_dict is not None:
            return batch_dict
        device = next(iter(x_dict.values())).device
        return {nt: torch.zeros(x.size(0), dtype=torch.long, device=device) for nt, x in x_dict.items()}

    def encode(self, data):
        # GraphNorm needs batch_dict per type 
        batch_dict = self._ensure_batch_dict(data.x_dict, getattr(data, 'batch_dict', None))

        # GNN out embeddings per type (dim gnn_out)
        h = self.gnn(data.x_dict, data.edge_index_dict, batch_dict)  # {'op':[O,d], 'slot':[S,d], ...}

        # Actor embeddings for pairing
        op_emb   = self.op_proj(h['op'])       # [O, pair_d]
        slot_emb = self.slot_proj(h['slot'])   # [S, pair_d]
        return h, op_emb, slot_emb

    def pairwise_logits(self, op_emb, slot_emb, action_ids, valid_mask):
        # action_ids: [A,2] (op_idx, slot_idx) from ObsPack
        if action_ids.numel() == 0 or op_emb.numel() == 0 or slot_emb.numel() == 0:
            dev = op_emb.device if op_emb.numel() else slot_emb.device
            return torch.empty(0, device=dev)

        oi = action_ids[:, 0]
        sj = action_ids[:, 1]
        left = op_emb[oi] @ self.W                    # [A, pair_d]
        scores = (left * slot_emb[sj]).sum(dim=-1)    # [A]
        return scores.masked_fill(~valid_mask, -1e9)

    def value(self, h):
        # mean-pool from GNN out embeddings 
        device = next(self.parameters()).device

        if 'op' in h and h['op'].numel() > 0:
            op_pool = h['op'].mean(dim=0)                 # [d]
            d = h['op'].shape[-1]
        else:
            d = h['slot'].shape[-1] if ('slot' in h and h['slot'].numel() > 0) else 0
            op_pool = torch.zeros(d, device=device)

        if 'slot' in h and h['slot'].numel() > 0:
            slot_pool = h['slot'].mean(dim=0)             # [d]
        else:
            slot_pool = torch.zeros(d, device=device)

        g = torch.cat([op_pool, slot_pool], dim=-1)       # [2d]
        return self.v_head(g).squeeze(-1)                 # scalar

    def forward(self, data, action_ids, valid_mask):
        h, op_emb, slot_emb = self.encode(data)
        logits = self.pairwise_logits(op_emb, slot_emb, action_ids, valid_mask)
        V = self.value(h)
        return logits, V
