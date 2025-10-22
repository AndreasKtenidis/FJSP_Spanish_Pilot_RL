# FJSP_Spanish_Pilot/rl/train_fjsp_ppo.py
import torch
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.optim import Adam
import json, os

from FJSP_Spanish_Pilot.utils.export_schedule import graph_assignments_to_json
from FJSP_Spanish_Pilot.rl.buffer import RolloutBufferFJSP
from FJSP_Spanish_Pilot.rl.rollout_many import rollout_many


def ppo_train(
    env,                    # FJSPEnv
    model,                  # ActorCriticFJSP
    obs_builder,            # ObservationBuilder
    *,
    device="cpu",
    updates=200,
    target_steps_per_update=32768,
    max_ep_len=2048,
    epochs=3,
    minibatch_size=1024,
    gamma=0.99,
    gae_lambda=0.95,
    clip_eps=0.2,
    value_coef=0.5,
    entropy_coef=0.01,
    lr=3e-4,
    kl_threshold=None,
    save_assigned_path: str | None = None
):
    model.to(device)
    optimizer = Adam(model.parameters(), lr=lr)

    for upd in range(1, updates + 1):
        # 1) Rollout collection 
        transitions, steps, rstats = rollout_many(
            env, model, obs_builder,
            target_steps=target_steps_per_update,
            max_ep_len=max_ep_len,
            device=device
        )
        buf = RolloutBufferFJSP()
        buf.extend(transitions)

        #  2) GAE / returns 
        buf.finalize_gae(gamma=gamma, lam=gae_lambda, device=device)

        #  Global advantage normalization (based only to non-noop samples) 
        with torch.no_grad():
            # all indices (indices = 0..len-1)
            idx_all = list(range(len(buf)))
            # actions, logp_old, values_old, returns, adv, obs_list, is_noop
            _, _, _, _, adv_all, _, is_noop_all = buf.tensors_for_indices(idx_all, device=device)
            mask = ~is_noop_all
            if mask.any():
                adv_mean = adv_all[mask].mean().item()
                adv_std  = adv_all[mask].std(unbiased=False).item()
                if adv_std < 1e-8:
                    adv_std = 1.0
            else:
                adv_mean, adv_std = 0.0, 1.0

        def norm_adv(x: torch.Tensor) -> torch.Tensor:
            return (x - adv_mean) / adv_std

        # ===== 3) PPO update =====
        model.train()
        last_kl = 0.0

        for _ in range(epochs):
            for idxs in buf.iter_minibatches(minibatch_size, shuffle=True):
                actions, logp_old, values_old, returns, adv, obs_list, is_noop = buf.tensors_for_indices(idxs, device=device)
                adv = norm_adv(adv)

                new_logp_list, entropy_list, vpred_list = [], [], []

                # Recompute per sample (variable action space)
                for k, obs in enumerate(obs_list):
                    data = obs_builder.build_heterodata(env.g, obs).to(device)
                    h, op_emb, slot_emb = model.encode(data)

                    # Value  (with NOOP - critic must no when noop happens )
                    vpred_list.append(model.value(h).view(1))

                    # Policy only for non-noop
                    if not is_noop[k]:
                        logits_t = model.pairwise_logits(
                            op_emb, slot_emb,
                            obs.action_ids.to(device),
                            obs.valid_mask.to(device)
                        )
                        
                        if logits_t.numel() == 0 or not torch.isfinite(logits_t).all():
                            new_logp_list.append(torch.tensor(0.0, device=device))
                            entropy_list.append(torch.tensor(0.0, device=device))
                            continue
                        dist_t = Categorical(logits=logits_t)
                        new_logp_list.append(dist_t.log_prob(actions[k]))
                        entropy_list.append(dist_t.entropy().mean())
                    else:
                        new_logp_list.append(torch.tensor(0.0, device=device))
                        entropy_list.append(torch.tensor(0.0, device=device))

                new_logp = torch.stack(new_logp_list, dim=0)         # [mb]
                entropy  = torch.stack(entropy_list, dim=0)          # [mb]
                v_pred   = torch.cat(vpred_list, dim=0).squeeze(-1)  # [mb]

                # ---- Policy loss ( non-noop) ----
                non_noop = (~is_noop)
                if non_noop.any():
                    ratio = (new_logp[non_noop] - logp_old[non_noop]).exp()
                    surr1 = ratio * adv[non_noop]
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv[non_noop]
                    policy_loss = -torch.min(surr1, surr2).mean()
                    ent = entropy[non_noop].mean()
                    last_kl = (logp_old[non_noop] - new_logp[non_noop]).mean().abs().item()
                else:
                    policy_loss = torch.tensor(0.0, device=device)
                    ent = torch.tensor(0.0, device=device)
                    last_kl = 0.0

                # ---- Value loss (with noop) with value clipping ----
                v_clipped = values_old + (v_pred - values_old).clamp(-clip_eps, clip_eps)
                v_loss1 = F.mse_loss(v_pred, returns, reduction="mean")
                v_loss2 = F.mse_loss(v_clipped, returns, reduction="mean")
                value_loss = torch.max(v_loss1, v_loss2)

                loss = policy_loss + value_coef * value_loss - entropy_coef * ent

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                optimizer.step()

            # Optional early-stop with KL per update
            if kl_threshold is not None and last_kl > kl_threshold:
                break
        #  save assignements 
        if save_assigned_path is not None:
            payload = graph_assignments_to_json(env.g)
            os.makedirs(os.path.dirname(save_assigned_path), exist_ok=True)
            with open(save_assigned_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)

        
        arr = getattr(env, "stats_epoch", {}).get("arrivals", 0)
        asg = getattr(env, "stats_epoch", {}).get("assignments", 0)
        nps = getattr(env, "stats_epoch", {}).get("noops", 0)
        print(f"[upd {upd:04d}] steps={steps} | episodes≈{rstats['episodes']} | avg_ep_R={rstats['avg_ep_reward']:.2f} "
            f"| arrivals={arr} | assigned={asg} | noops={nps}")


       
        buf.clear()
