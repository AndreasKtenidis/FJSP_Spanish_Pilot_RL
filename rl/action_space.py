# action_space.py
import torch

def masked_logits_pairwise(op_emb, slot_emb, action_ids, valid_mask):
    """
    op_emb:   [O, d]
    slot_emb: [S, d]
    action_ids: [A,2] (op_idx, slot_idx)
    valid_mask: [A] bool

    επιστρέφει logits [A] (με -inf στα invalid)
    """
    if op_emb.numel() == 0 or slot_emb.numel() == 0:
        return torch.empty(0, device=op_emb.device)

    oi = action_ids[:,0]
    sj = action_ids[:,1]
    
    scores = (op_emb[oi] * slot_emb[sj]).sum(dim=-1)  # [A]
    scores[~valid_mask] = -1e9
    return scores

def masked_sample(logits):
    # categorical sampling with masking (assumes invalid = -1e9)
    probs = torch.softmax(logits, dim=-1)
    # if everything 0 then use unifrom for safety
    if torch.isnan(probs).any() or probs.sum() == 0:
        probs = torch.ones_like(probs) / probs.numel()
    dist = torch.distributions.Categorical(probs=probs)
    a = dist.sample()
    logp = dist.log_prob(a)
    return a, logp, probs

def unflatten_action(a_id, action_ids, op_ids, slot_ids):
    i, j = action_ids[a_id].tolist()
    return op_ids[i], slot_ids[j]
