# FJSP_Spanish_Pilot/scripts/main.py

if __name__ == "__main__" and __package__ is None:
    import sys
    from pathlib import Path
   
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from pathlib import Path
import torch
from FJSP_Spanish_Pilot.data.factory_loader import FactoryLoader
from FJSP_Spanish_Pilot.data.request_source import RequestSource
from FJSP_Spanish_Pilot.graph.obs_builder import ObservationBuilder
from FJSP_Spanish_Pilot.environment.masks import MaskBuilder
from FJSP_Spanish_Pilot.rl.env_fjsp import FJSPEnv
from FJSP_Spanish_Pilot.rl.env_fjsp import SimpleRequestGenerator
from FJSP_Spanish_Pilot.models.actor_critic_fjsp import ActorCriticFJSP
from FJSP_Spanish_Pilot.rl.train_ppo import ppo_train
from FJSP_Spanish_Pilot.environment.services import ALL_SERVICES



def main():
    # =======================
    # 1) Factory + Transitions 
    # =======================
    
    factory_path = "/home/aktenidis/JSSPprojects/FJSP_Spanish_Pilot/synthetic_data/factory_transition.json"
    loader = FactoryLoader(factory_path, horizon_days=30, default_transition=0)
    g0, transition_matrix, t0 = loader.load()

    start_now = t0.hour*60 + t0.minute  
    mask_builder = MaskBuilder()
    obs_builder  = ObservationBuilder(mask_builder)

    # =======================
    # 2) Request Source → RequestGenerator from Request repository 
    # =======================
    
    
    # requests_dir = "/home/aktenidis/JSSPprojects/FJSP_Spanish_Pilot/synthetic_data"
    # req_paths = sorted(glob.glob(str(Path(requests_dir) / "*.json")))
    # req_gen = RequestSource(paths=req_paths, t0=t0).build_generator()

    # =======================
    # 3) SimpleRequestGenerator (Poisson + Env)
    # =======================
    req_gen = SimpleRequestGenerator(
    services_catalog=ALL_SERVICES,    
    lam_per_hour=6.0,
    parts_range=(1, 500),
    multiplier_range=(0.0, 1.0),
    due_days_range=(2, 7),
    due_margin_days=2,
    customer_tt_range=(0, 240),
    rng_seed=42
    )

    env = FJSPEnv(
        g=g0,
        obs_builder=obs_builder,
        request_gen=req_gen,
        transition_matrix=transition_matrix,
        horizon_minutes=7*24*60,
        start_now=start_now,
        advance_policy="event",
        fixed_dt=1.0,
        verbose=True,  
        log_jsonl_path=str(Path("/home/aktenidis/JSSPprojects/FJSP_Spanish_Pilot/logs") / "events.jsonl")
    )

    # =======================
    # 4) Model 
    # =======================
    obs = env.reset()
    hetero = obs_builder.build_heterodata(env.g, obs)
    in_dims = {nt: hetero[nt].x.size(1) for nt in hetero.node_types}
    model = ActorCriticFJSP(in_dims, hidden_dim=128, gnn_out=64, heads=4, dropout=0.1, pair_d=128)

   
    # =======================
    # 5) Train (PPO)
    # =======================
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ppo_train(
        env, model, obs_builder,
        device=device,
        updates=200,
        target_steps_per_update=32768,
        max_ep_len=2048,
        epochs=3,
        minibatch_size=1024,
        gamma=0.99, gae_lambda=0.95,
        clip_eps=0.2, value_coef=0.5, entropy_coef=0.01,
        lr=3e-4,
        kl_threshold=None,
        save_assigned_path=str(Path("Requests_training") / "final_assignments.json")  
    )
    


if __name__ == "__main__":
    main()
