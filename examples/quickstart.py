"""ParaDeAl quick start: solve a whole grid of sparse-regression problems at once.

    python examples/quickstart.py            # uses the GPU if one is available
"""
import numpy as np

import paradeal

# 1. Data: correlated Gaussian design, 20 true features, signal-to-noise ratio 5. Columns are standardized to
#    mean 0 and unit L2 norm, which ParaDeAl checks before solving.
d = paradeal.make_synthetic(n=500, p=5000, k_star=20, snr=5.0, rho=0.5, seed=0)
X, y = d["X"], d["y"]

# 2. Best subset with ridge penalty (L0+L2): a 4 x 5 grid of (k, lambda2), all solved together.
res = paradeal.fit(X, y, k=[5, 10, 20, 40], lambda2=list(np.geomspace(1e-3, 1.0, 5)))
print(res.summary())
print("objective per (k, lambda2):\n", res.configs.reshape(res.objective)[:, 0, :, 0, 0].round(3))
best = int(np.argmin(res.objective))      # lowest training objective (in practice, select on validation error)
found = len(np.intersect1d(res.supports()[best], d["support"]))
print(f"configuration {best} (k = {res.configs.k[best]}): {found} of the 20 true features found")

# 3. The same with options changed at the call (names as in ParaDeAlConfig.describe()).
res2 = paradeal.fit(X, y, k=[5, 10, 20, 40], lambda2=[0.01], gradient="two_products",
                    active_set_size_multiplier=5, pair_swaps=False, shrinking="flag")
print(res2.summary())

# 4. An explicit list of configurations (tuple search) in mode L0+L1+L2.
cs = paradeal.tuples([{"k": 10, "lambda1": 0.05, "lambda2": 0.01},
                      {"k": 20, "lambda1": 0.01, "lambda2": 0.1}])
print("L0+L1+L2 objectives:", paradeal.fit(X, y, cs, mode="L0L1L2").objective)

# 5. Elastic net (L1+L2, no limit on the number of features) on a lambda grid.
en = paradeal.fit(X, y, lambda1=[0.5, 0.1, 0.02], lambda2=[0.01, 0.1], mode="L1L2")
print(en.summary())
print("elastic net support sizes:", en.support_size)

# 6. All options, their defaults (the final Section 5 configuration of the paper, arXiv:2611.03529) and meanings.
print(paradeal.ParaDeAlConfig().describe())
