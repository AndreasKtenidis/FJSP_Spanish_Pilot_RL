# FJSP_Spanish_Pilot/rl/rollout_many.py
from __future__ import annotations
import torch
from torch.distributions import Categorical

NOOP_ID = -1  # no step

@torch.no_grad()
def rollout_many(env, model, obs_builder, target_steps: int, max_ep_len: int, device: str = "cpu"):
    transitions = []
    total_steps = 0
    episodes = 0
    total_reward_sum = 0.0

    model.eval()

    while total_steps < target_steps:
        obs = env.reset()
        ep_steps = 0
        ep_reward = 0.0

        for _ in range(max_ep_len):
            # ----  HeteroData & embeddings ( value head) ----
            data = obs_builder.build_heterodata(env.g, obs).to(device)
            h, op_emb, slot_emb = model.encode(data)
            V = model.value(h).detach()

            # ---- NOOP chance: no legal action ----
            no_valid = (obs.valid_mask.numel() == 0) or (not obs.valid_mask.any().item())
            if no_valid:
                next_obs, r, done, info = env.noop_step(obs, penalty=-0.1)

                transitions.append({
                    "obs": obs,
                    "action": torch.tensor(NOOP_ID, dtype=torch.long),  
                    "logp_old": torch.tensor(0.0, device=device),       
                    "value_old": V,                                     # hold critic value
                    "reward": float(r),
                    "done": bool(done),
                    "is_noop": True
                })
                total_steps += 1
                ep_steps += 1
                ep_reward += float(r)
                obs = next_obs
                if done or total_steps >= target_steps:
                    break
                continue

            # ---- normal action ----
            logits = model.pairwise_logits(
                op_emb, slot_emb,
                obs.action_ids.to(device),
                obs.valid_mask.to(device)
            )

            # check NaN/Inf: graceful fallback to NOOP
            if (logits.numel() == 0) or (not torch.isfinite(logits).all()):
                next_obs, r, done, info = env.noop_step(obs, penalty=-0.1)
                transitions.append({
                    "obs": obs,
                    "action": torch.tensor(NOOP_ID, dtype=torch.long),
                    "logp_old": torch.tensor(0.0, device=device),
                    "value_old": V,
                    "reward": float(r),
                    "done": bool(done),
                    "is_noop": True
                })
                total_steps += 1
                ep_steps += 1
                ep_reward += float(r)
                obs = next_obs
                if done or total_steps >= target_steps:
                    break
                continue

            dist = Categorical(logits=logits)
            a_id = dist.sample()
            logp = dist.log_prob(a_id)

            next_obs, r, done, info = env.step(int(a_id.item()), obs)

            transitions.append({
                "obs": obs,
                "action": a_id.detach().cpu(),
                "logp_old": logp.detach().cpu(),
                "value_old": V.cpu(),
                "reward": float(r),
                "done": bool(done),
                "is_noop": False
            })
            total_steps += 1
            ep_steps += 1
            ep_reward += float(r)
            obs = next_obs

            if done or total_steps >= target_steps:
                break

        episodes += 1
        total_reward_sum += ep_reward

    stats = {
        "episodes": episodes,
        "steps": total_steps,
        "avg_ep_reward": total_reward_sum / max(1, episodes),
    }
    return transitions, total_steps, stats
