# d3rlpy IQL and AWAC, offline, on a tiny self-made Pendulum dataset (random actions, 10 episodes x 200 steps).
# Library: d3rlpy 2.8.1, torch 2.15.0+cpu, gymnasium 1.0.0 (d3rlpy 2.8.1 pins gymnasium==1.0.0), throwaway venv, CPU.
# Purpose: prove the API runs end to end (dataset -> fit -> predict); 500 gradient steps on random data learn nothing useful.
# Result (ran OK, 2026-12-14): both fit 500 steps and predict; 6 s wall. IQL critic_loss 6.9; AWAC actor_loss ~4e4: d3rlpy sums -log pi * w over the batch, with w = softmax(A/lam) * N (awac_impl.py:61, 104-106); the size does not depend on lam (4.2e4 / 5.4e4 / 5.5e4 / 5.6e4 at lam 1 / 10 / 100 / 1e4, re-run 2026-12-15; a second re-run gave 4.1e4 at lam 1 and 5.5e4 at lam 1e4). Not a temperature lesson: read the loss's trend, not its size.
import numpy as np, gymnasium as gym, d3rlpy
env, rows = gym.make("Pendulum-v1"), []
for ep in range(10):
    o, _ = env.reset(seed=ep)
    for t in range(200): a = env.action_space.sample(); o2, r, te, tr, _ = env.step(a); rows.append((o, a, r, te, tr)); o = o2
O, A, R, T, TO = (np.array(x, dtype=np.float32) for x in zip(*rows))
data = d3rlpy.dataset.MDPDataset(O, A, R, T, timeouts=TO)  # one transition per row; episode ends from terminals/timeouts
for cfg in (d3rlpy.algos.IQLConfig(), d3rlpy.algos.AWACConfig(batch_size=256)):
    algo = cfg.create(device="cpu"); algo.fit(data, n_steps=500, n_steps_per_epoch=500, show_progress=False, logger_adapter=d3rlpy.logging.NoopAdapterFactory())
    print(type(cfg).__name__, "-> action for first obs:", algo.predict(O[:1]))
