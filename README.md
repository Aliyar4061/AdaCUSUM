<div align="center">

# AdaCUSUM

**Adaptive Cumulative Sum Optimization for Drift-Aware and Spike-Resilient Deep Learning**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-2ea44f)](LICENSE)
[![Auxiliary Memory](https://img.shields.io/badge/Auxiliary_Memory-O(1)_5_Scalars-blueviolet)](#mathematical-formulation)
[![Non-Stationary Wins](https://img.shields.io/badge/Non--Stationary_Wins-16%2F16_BH--FDR_%7C_80%2F80_Seeds-brightgreen)](#key-empirical-highlights)
[![Variance Reduction](https://img.shields.io/badge/Variance_Reduction-%3E100x_vs_AdamW-orange)](#non-stationary-corrupted-shard-stress-benchmarks-5-seeds)

*A single-pass, $\mathcal{O}(1)$ auxiliary-memory adaptive optimizer uniting Statistical Process Control (CUSUM) with decoupled adaptive moment estimation.*

[Abstract](#abstract) • [Notebooks](#reproducible-notebooks--raw-5-seed-results) • [Algorithm & Math](#mathematical-formulation) • [PyTorch Code](#pytorch-implementation) • [Benchmarks](#benchmark-results-5-paired-seeds) • [Repository Map](#repository-structure) • [Citation](#citation)

</div>

---

## Abstract

First-order adaptive optimizers such as AdamW rely on reactive per-coordinate moment updates, leaving them vulnerable to heavy-tailed gradient shocks, noisy-label memorization, and sluggish non-stationary adaptation. Existing remedies nearly double compute with extra perturbation memory (Sharpness-Aware Minimization, SAM), apply stateless norm clipping that becomes blind to directional corruption once norms are normalized, or rescale steps reactively (AdaBelief) without sequential change-point detection.

We propose **Adaptive Cumulative Sum (AdaCUSUM)**, a single-pass optimizer embedding $\mathcal{O}(1)$ auxiliary-memory Statistical Process Control (SPC) into decoupled adaptive optimization. AdaCUSUM standardizes log-compressed, group-level normalized gradient innovation ($\mathcal{I}_t$) against an online Exponentially Weighted Moving Average (EWMA) baseline, conditions a bounded spike gate ($\gamma_t \in [0.25, 1]$) and drift-adaptive momentum ($\beta_{1,t}$) on the **confirmed pre-shock drift state ($d_{t-1}$)**, and updates a decayed one-sided CUSUM detector ($S_t \to d_t$) for subsequent steps. This causal ordering eliminates same-step brake self-release on isolated shocks while quadratic moment gating ($\tilde{g}_t = \gamma_t^2 g_t$) imparts **quartic ($\gamma_t^4$) impulse shielding** to second-moment accumulators prior to variance pollution; sustained distributional drift releases the brake and lowers $\beta_{1,t}$.

Theoretically, we prove deterministic detector envelopes, minimum run-length separation, finite-time quiet reset, causal quartic shielding (**Proposition 1**), and time-varying Lyapunov non-convex convergence under exact online $\mathcal{F}_t$-adapted spike gating and $\mathcal{F}_{t-1}$-measurable adaptive momentum for arbitrary $\beta_1 \in [0, 1)$ (including $\beta_1 = 0.9$) without AMSGrad monotonicity (**Theorem 1 & Corollary 1**), recovering $\mathcal{O}((1 + \sigma^2)/\sqrt{T})$ stochastic and $\mathcal{O}(1/T)$ noise-free rates under sublinear control variation while guaranteeing bounded $\mathcal{O}(p)$ stationarity-neighborhood stability under a persistent shock rate $p > 0$.

---

## Key Empirical Highlights

Evaluated across **9 experimental studies ($440$ independent five-seed training runs)** spanning **6 multi-modal benchmarks** (`AG News`, `ImageNet-100`, `CIFAR-100`, `Pascal VOC 2007`, non-stationary `IMDB 50K`, and non-stationary `WikiText-2`), **9 optimizers**, and **static/adaptive gradient clippers**:

- **Unanimous Non-Stationary Dominance ($16/16$ BH-FDR, $80/80$ Seeds):** Using an identical scale-invariant Transformer calibration without per-task retuning, AdaCUSUM sweeps all 8 baselines on both **DistilBERT / IMDB 50K** ($87.23 \pm 0.34\%$ clean accuracy; $+5.01\%$ over AdamW, $p_{\text{FDR}} = 0.0306$; $+12.06\%$ over SAM, $p_{\text{FDR}} = 0.0144$) and **GPT-2 Small / WikiText-2** ($18.12 \pm 0.08$ validation PPL; $+1.24$ PPL over AdamW, $p_{\text{FDR}} = 0.0260$; $+4.42$ PPL over SAM, $p_{\text{FDR}} = 0.0047$).

- **Over $100\times$ Cross-Seed Variance Reduction ($16/16$ Pitman–Morgan FDR):** Cuts cross-seed variance by **$101.7\times$** vs. AdamW on IMDB 50K ($p_{\text{PM,FDR}} = 0.0033$) and **$106.8\times$** vs. AdamW on GPT-2 Small ($p_{\text{PM,FDR}} = 0.0013$), with outlier-free worst-seed bounds ($86.88\%$ floor on IMDB; $18.22$ ceiling on WikiText-2).

- **Direction-Aware Complementarity with Gradient Clipping:** In a controlled 5-seed GPT-2 Small study against `Clip(1.0)`, `AutoClip(p=10)`, and `ZClip(z=2.5)`, pairing **`AdaCUSUM + Clip(1.0)`** continues detecting post-clip reversed-token shards (`Shard Gate = 0.481` vs. `Clean = 0.979`) and ranks **#1 overall** ($17.42 \pm 0.02$ PPL, $\text{CV} = 0.09\%$, sweeping $5/5$ paired seeds over `AdamW + Clip(1.0)` with $3.3\times$ lower variance).

- **Zero-Harm Clean Scaling & Single-Pass Efficiency:** Maintains statistical parity with AdamW across all 6 stationary settings ($p_{\text{FDR}} \ge 0.05$) at **AdamW-equivalent peak VRAM** (within $0.1\%$ in homogeneous suites; exact $0.0\text{ MB}$ overhead on $124.4\text{M}$-param GPT-2 Small), adds only $+0.7\%$ to $+4.8\%$ same-session pure SPC latency over `AdaCUSUM-R0`, and runs **$38.9\%$–$49.0\%$ faster than dual-pass SAM** (saving up to $474.7\text{ MB}$ VRAM).

- **Best Minimax Reliability (Zero Domain Collapses):** Achieves **#2 equal-weight rank** ($3.17$ vs. $3.50$ AdaCUSUM-R0, $3.67$ AdamW, $5.33$ SAM), **#1 minimax worst-case rank ($5$)**, and **35 total BH-FDR wins** ($16$ non-stationary across all baselines $+$ $19$ stationary against slower-converging or magnitude-blind baselines).

---

## Reproducible Notebooks & Raw 5-Seed Results

All 8 Jupyter notebooks reproducing every table, statistical test, and figure across the 9 studies ($440$ runs)—together with their verified raw 5-seed JSON result logs—can be launched directly in Google Colab or Kaggle with one click:

| Paper Section | Experiment & Backbone / Dataset | Runs | Launch Notebook | Raw 5-Seed JSON Results |
| :--- | :--- | :---: | :---: | :---: |
| Sec. 5.1 & 5.7.2 | **Exp 1:** BERT-base on AG News ($10\%/30\%$ asymmetric noise + calibration verification) | 100 | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aliyar4061/AdaCUSUM/blob/main/Exp1_AGNews_BERT_Noise_and_Calib.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aliyar4061/AdaCUSUM/blob/main/Exp1_AGNews_BERT_Noise_and_Calib.ipynb) | [9-Opt Metrics JSON](Exp1.%20agnews_metrics_5seeds_causal_v9.json) · [Calibration JSON](Exp1.%20agnews_calibration_5seeds_causal_v9.json) |
| Sec. 5.2 | **Exp 2:** ConvNeXt-Tiny on Clean ImageNet-100 ($224\times 224$ scalability) | 45 | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aliyar4061/AdaCUSUM/blob/main/Exp2_ImageNet100_ConvNeXt_Clean.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aliyar4061/AdaCUSUM/blob/main/Exp2_ImageNet100_ConvNeXt_Clean.ipynb) | [ImageNet-100 JSON](Exp2.%20imagenet100_metrics_causal_5seeds_v4.json) |
| Sec. 5.3 | **Exp 3:** DeiT-Small (ViT) on CIFAR-100 ($20\%/40\%$ superclass noise, homogeneous `math_sdp`) | 90 | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aliyar4061/AdaCUSUM/blob/main/Exp3_CIFAR100_DeiT_VisionNoise.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aliyar4061/AdaCUSUM/blob/main/Exp3_CIFAR100_DeiT_VisionNoise.ipynb) | [CIFAR-100 JSON](Exp3.%20cifar100_deit_noise_5seeds_causal_v4_homog.json) |
| Sec. 5.4 | **Exp 4:** Faster R-CNN (ResNet-50-FPN) on Pascal VOC 2007 (object detection) | 45 | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aliyar4061/AdaCUSUM/blob/main/Exp4_PascalVOC_FasterRCNN_Detection.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aliyar4061/AdaCUSUM/blob/main/Exp4_PascalVOC_FasterRCNN_Detection.ipynb) | [Pascal VOC JSON](Exp4.%20detection_metrics_causal_5seeds_v5.json) |
| Sec. 5.5 | **Exp 5:** DistilBERT on Non-Stationary IMDB 50K ($5\%$ $8\times$ corrupted shards) | 45 | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aliyar4061/AdaCUSUM/blob/main/Exp5_IMDB50K_DistilBERT_NonStatStress.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aliyar4061/AdaCUSUM/blob/main/Exp5_IMDB50K_DistilBERT_NonStatStress.ipynb) | [IMDB Stress JSON](Exp5.%20imdb_nonstationary_9opts_5seeds_causal_v3.json) |
| Sec. 5.6.1–5.6.3 | **Exp 6:** GPT-2 Small ($124.4\text{M}$) on Non-Stationary WikiText-2 (causal LM stress) | 45 | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aliyar4061/AdaCUSUM/blob/main/Exp6_GPT2_WikiText2_NonStatStress.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aliyar4061/AdaCUSUM/blob/main/Exp6_GPT2_WikiText2_NonStatStress.ipynb) | [GPT-2 9-Opt JSON](Exp6.%20gpt2_wikitext2_9opts_5seeds_causal_v3.json) |
| Sec. 5.6.4 | **Exp 7:** GPT-2 Small vs. `Clip(1.0)`, `AutoClip(p=10)` & `ZClip(z=2.5)` complementarity | 30 | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aliyar4061/AdaCUSUM/blob/main/Exp7_GPT2_WikiText2_Clipping_Study.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aliyar4061/AdaCUSUM/blob/main/Exp7_GPT2_WikiText2_Clipping_Study.ipynb) | [GPT-2 Clipping JSON](Exp7.%20gpt2_clipping_comparison_5seeds_v1.json) |
| Sec. 5.7.1 | **Exp 8:** DistilBERT on IMDB 50K Mechanistic Ablation & Sensitivity ($8$ configs) | 40 | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aliyar4061/AdaCUSUM/blob/main/Exp8_IMDB50K_DistilBERT_Ablation.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/Aliyar4061/AdaCUSUM/blob/main/Exp8_IMDB50K_DistilBERT_Ablation.ipynb) | [IMDB Ablation JSON](Exp8.%20imdb_ablation_sensitivity_5seeds_causal_v4.json) |

### Running on Kaggle vs. Google Colab

- **Kaggle (Recommended for exact reproduction):** Click **Open in Kaggle**, select **GPU T4 x2** (or **T4 x1** for Exp 4), attach the offline Kaggle datasets listed in each notebook header, and run. Every notebook features atomic JSON auto-resume and automatic LaTeX/figure export.
- **Google Colab:** Click **Open in Colab**, select a GPU runtime (*Runtime → Change runtime type → T4 / L4 / A100*), and point the dataset/model paths at the top of the notebook to your local `/content` or HuggingFace cache directory (setting `HF_DATASETS_OFFLINE=0` and `TRANSFORMERS_OFFLINE=0` if downloading online).

---

## Mathematical Formulation

### Operational Flowchart

> Place the exported algorithm flowchart or pseudocode figure at `assets/adacusum_flowchart.png` to display it below.

```text
Incoming Gradient g_t
   ├──► Group-Level Direction-Aware Innovation:
   │        I_t = mean( (g_t - m_bar_{t-1})^2 / (v_bar_{t-1} + eps) )
   ├──► Log Compression & EWMA Standardization:
   │        x_t -> z_t = clip( (x_t - mu_{t-1}) / (nu_{t-1} + eps_det), -8, 8 )
   ├──► Causal Pre-Shock Controls (using d_{t-1}):
   │        • Spike Gate:      gamma_t   = clip( 1 - rho_s * r * (1 - d_{t-1}) * phi((z_t - tau_s)/T_s), 0.25, 1 )
   │        • Drift Momentum:  beta_{1,t} = beta_1 * (1 - rho_d * r * d_{t-1})
   ├──► Decayed One-Sided CUSUM Update (stored for t+1):
   │        • S_t = max( 0, gamma_decay * S_{t-1} + clip(z_t, 0, c_max) - k )
   │        • d_t = phi( (S_t - h) / T_d )
   └──► Quadratic Moment Shielding & Decoupled Step:
            • g_tilde_t = gamma_t^2 * g_t      (imparts quartic gamma_t^4 shielding to v_t!)
            • m_t = beta_{1,t} * m_{t-1} + (1 - beta_{1,t}) * g_tilde_t
            • v_t = beta_2 * v_{t-1} + (1 - beta_2) * g_tilde_t^2
            • theta_t = (1 - eta * lambda) * theta_{t-1} - eta * gamma_t * m_hat_t / (sqrt(v_hat_t) + eps)
```

### Core Equations

**1. Group-Level Direction-Aware Normalized Innovation** (for $t > 1$):

$$
\mathcal{I}_t = \frac{1}{N} \sum_{i=1}^{N} \frac{(g_{t,i} - \bar{m}_{t-1,i})^2}{\bar{v}_{t-1,i} + \epsilon},
\qquad
\bar{m}_{t-1} = \frac{m_{t-1}}{1 - \beta_1^{t-1}},
\quad
\bar{v}_{t-1} = \frac{v_{t-1}}{1 - \beta_2^{t-1}}
$$

**2. Logarithmic Compression & Online EWMA Standardization:**

$$
z_t = \mathrm{clip}\!\left(\frac{x_t - \mu_{t-1}}{\sqrt{\max(\nu_{t-1}^2, \nu_{\min}^2)} + \epsilon_{\text{det}}},\, -8,\, 8\right)
$$

where $x_t = \log(1 + \max(\mathcal{I}_t, 0))$ in the conservative stationary preset and $x_t = \log(\max(\mathcal{I}_t, \epsilon_{\text{det}}))$ (with spike-frozen EWMA updates) in the scale-invariant Transformer preset.

**3. Causal Pre-Shock Spike Gate & Drift-Adaptive Momentum** (conditioned on $d_{t-1}$):

$$
\gamma_t = \mathrm{clip}\!\big(1 - \rho_s \, r \, (1 - d_{t-1}) \, \psi_t,\; \gamma_{\min},\; 1.0\big),
\qquad
\beta_{1,t} = \beta_1 \big(1 - \rho_d \, r \, d_{t-1}\big)
$$

where $\psi_t = \phi((z_t - \tau_{\text{spike}})/T_s)$, $\phi(u) = (1 + e^{-u})^{-1}$, and $\gamma_{\min} = 0.25$.

**4. Decayed One-Sided CUSUM Update** (stored for step $t + 1$):

$$
S_t = \max\!\big(0,\; \gamma_{\text{decay}} S_{t-1} + \mathrm{clip}(z_t, 0, c_{\max}) - k\big),
\qquad
d_t = \phi\!\left(\frac{S_t - h}{T_d}\right)
$$

**5. Quadratic Moment Gating & Decoupled Parameter Update:**

$$
\tilde{g}_t = \gamma_t^2 g_t, \qquad
v_t = \beta_2 v_{t-1} + (1 - \beta_2) \gamma_t^4 g_t^2, \qquad
\theta_t = (1 - \eta \lambda)\theta_{t-1} - \eta \, \gamma_t \, \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
$$

---

### Why AdaCUSUM Works: Five Mechanistic Advantages

| Mechanism | Design Principle | Practical Consequence |
| :--- | :--- | :--- |
| **1. Causal Pre-Shock Gating ($d_{t-1}$)** | Spike gate $\gamma_t$ and momentum $\beta_{1,t}$ read $d_{t-1}$ *before* updating $(S_t, d_t)$. | Eliminates same-step brake self-release on isolated heavy-tailed shocks, driving $\gamma_t \to 0.26$ immediately when an outlier hits a quiet stream. |
| **2. Quartic Second-Moment Shielding ($\gamma_t^4$)** | Applies $\tilde{g}_t = \gamma_t^2 g_t$ *before* updating $m_t$ and $v_t$. | Attenuates outlier squared-gradient energy entering $v_t$ by up to $256\times$ ($>210\times$ empirically on GPT-2 / DistilBERT), preventing prolonged step-size distortion. |
| **3. Drift–Spike Synergy via CUSUM** | Decayed one-sided CUSUM requires consecutive above-allowance steps to lift $d_t \to 1$. | Isolated outliers reset within $\sim 6$ quiet steps, whereas genuine regime shifts release the spike brake via $(1 - d_{t-1})$ and prevent the $-4.25\%$ brake-lockup collapse of isolated spike gating. |
| **4. Direction-Aware Complementarity** | Monitors normalized directional residual $(g_t - \bar{m}_{t-1})^2$ rather than raw norm $\|g_t\|_2$. | Remains effective even after tight `Clip(1.0)` equalizes all gradient norms, detecting reversed-token shards (`Shard Gate = 0.481`) and cutting variance by $3.3\times$ vs. `AdamW + Clip(1.0)`. |
| **5. Single-Pass $\mathcal{O}(1)$ Auxiliary Memory** | Stores only 5 scalars $(\mu_t, \nu_t^2, S_t, d_t, o)$ per parameter group. | Matches AdamW's exact GPU VRAM footprint ($0.0\text{ MB}$ delta on GPT-2 Small) and runs $38.9\%$–$49.0\%$ faster than dual-pass SAM. |

---

## PyTorch Implementation

The standalone `AdaCUSUM` optimizer below matches **Algorithm 1** and supports both the **scale-invariant Transformer preset** (`preset="nonstationary"`, recommended whenever distributional drift or corrupted shards may occur) and the **conservative stationary preset** (`preset="stationary"`), as well as the exact ablated baseline (`robustness=0.0`, $\equiv$ AdamW).

```python
import torch
from torch.optim.optimizer import Optimizer


class AdaCUSUM(Optimizer):
    """
    Causal AdaCUSUM (pre-shock drift state d_{t-1}) with O(1) auxiliary memory.

    Presets:
      - preset="nonstationary" (Recommended general/Transformer calibration):
            Scale-invariant log(max(I_t, eps_det)) innovation, spike-frozen
            EWMA baseline updates, k=0.35, h=2.5, c_max=3.0, tau_spike=2.0.
      - preset="stationary" (Conservative Algorithm 1 default):
            log(1 + max(I_t, 0)) innovation, k=1.0, h=5.0, c_max=2.0, tau_spike=3.0.
      - Setting robustness=0.0 disables SPC identically (AdaCUSUM-R0 == AdamW).
    """

    _PRESETS = {
        "stationary": dict(
            scale_invariant=False,
            freeze_ewma_on_spike=False,
            var_floor=2.5e-2,
            baseline_alpha=1.0e-2,
            drift_alpha=1.0e-1,
            cusum_decay=0.90,
            cusum_allowance=1.00,
            cusum_pos_cap=2.00,
            cusum_threshold=5.00,
            drift_temp=1.00,
            spike_threshold=3.00,
            spike_temp=0.75,
            max_drift_mom_drop=0.25,
        ),
        "nonstationary": dict(
            scale_invariant=True,
            freeze_ewma_on_spike=True,
            var_floor=1.0e-2,
            baseline_alpha=1.5e-2,
            drift_alpha=1.2e-1,
            cusum_decay=0.90,
            cusum_allowance=0.35,
            cusum_pos_cap=3.00,
            cusum_threshold=2.50,
            drift_temp=0.60,
            spike_threshold=2.00,
            spike_temp=0.50,
            max_drift_mom_drop=0.30,
        ),
    }

    _WARMUP_OBSERVATIONS = 5
    _MAX_STD_RESIDUAL = 8.0
    _MAX_SPIKE_ATTEN = 0.75
    _GATE_FLOOR = 0.25
    _EPS_DET = 1.0e-8

    def __init__(
        self,
        params,
        lr=1e-4,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
        robustness=1.0,
        preset="nonstationary",
        maximize=False,
    ):
        if preset not in self._PRESETS:
            raise ValueError(
                f"Unknown preset '{preset}'. Choose 'nonstationary' or 'stationary'."
            )
        cfg = self._PRESETS[preset]
        defaults = dict(
            lr=float(lr),
            betas=tuple(map(float, betas)),
            eps=float(eps),
            weight_decay=float(weight_decay),
            robustness=float(robustness),
            maximize=bool(maximize),
            preset=str(preset),
            **cfg,
        )
        super().__init__(params, defaults)
        self.reset_telemetry()

    def reset_telemetry(self):
        self.total_opt_steps = 0
        self.spike_trigger_steps = 0
        self.drift_trigger_steps = 0
        self.gate_sum = 0.0
        self.min_gate = 1.0
        self.max_cusum = 0.0
        self.last_gate = 1.0
        self.last_drift = 0.0

    def get_telemetry_summary(self):
        denom = max(1, self.total_opt_steps)
        return {
            "spike_trigger_rate": float(self.spike_trigger_steps / denom),
            "drift_trigger_rate": float(self.drift_trigger_steps / denom),
            "mean_gate": float(self.gate_sum / denom),
            "min_gate": float(self.min_gate),
            "max_cusum": float(self.max_cusum),
        }

    def _detector(self, group):
        owner = group["params"][0]
        s = self.state[owner]
        if "_det" not in s:
            s["_det"] = {
                "init": False,
                "obs": 0,
                "mean": torch.zeros((), device=owner.device, dtype=torch.float32),
                "var": torch.full(
                    (), group["var_floor"], device=owner.device, dtype=torch.float32
                ),
                "cusum": torch.zeros((), device=owner.device, dtype=torch.float32),
                "prev_drift": torch.zeros((), device=owner.device, dtype=torch.float32),
            }
        return s["_det"]

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            params = group["params"]
            if not params:
                continue
            owner = params[0]
            beta1, beta2 = group["betas"]
            eps, rob = group["eps"], group["robustness"]
            lr, wd = group["lr"], group["weight_decay"]

            active = []
            for p in params:
                if p.grad is None:
                    continue
                g = p.grad.detach()
                if group["maximize"]:
                    g = -g
                sd = (
                    torch.float32
                    if p.dtype in (torch.float16, torch.bfloat16)
                    else p.dtype
                )
                st = self.state[p]
                if "exp_avg" not in st:
                    st["step"] = 0
                    st["exp_avg"] = torch.zeros_like(p, dtype=sd)
                    st["exp_avg_sq"] = torch.zeros_like(p, dtype=sd)
                active.append((p, g.to(sd), st))
            if not active:
                continue

            # Confirmed pre-shock drift state d_{t-1} governs all current-step controls
            drift_ctrl = torch.zeros((), device=owner.device, dtype=torch.float32)
            spike = torch.zeros_like(drift_ctrl)
            gate = torch.ones_like(drift_ctrl)
            c_val = 0.0

            if rob > 0.0:
                innov_sum = torch.zeros((), device=owner.device, dtype=torch.float32)
                innov_n = 0
                for p, g, st in active:
                    step = int(st["step"])
                    if step == 0:
                        continue
                    b1c_prev = max(1.0 - beta1 ** step, self._EPS_DET)
                    b2c_prev = max(1.0 - beta2 ** step, self._EPS_DET)
                    m_prev = st["exp_avg"] / b1c_prev
                    v_prev = st["exp_avg_sq"] / b2c_prev
                    diff = g.float() - m_prev.float()
                    innov_sum.add_((diff.square() / (v_prev.float() + eps)).sum())
                    innov_n += g.numel()

                det = self._detector(group)
                if innov_n > 0:
                    innov = innov_sum / float(innov_n)
                    if group["scale_invariant"]:
                        x = torch.log(innov.clamp_min(self._EPS_DET))
                    else:
                        x = torch.log1p(innov.clamp_min(0.0))

                    if not det["init"]:
                        det["mean"].copy_(x)
                        det["var"].fill_(group["var_floor"])
                        det["cusum"].zero_()
                        det["prev_drift"].zero_()
                        det["init"], det["obs"] = True, 1
                    else:
                        std = torch.sqrt(det["var"].clamp_min(group["var_floor"]))
                        z = ((x - det["mean"]) / (std + self._EPS_DET)).clamp(
                            -self._MAX_STD_RESIDUAL, self._MAX_STD_RESIDUAL
                        )

                        if det["obs"] >= self._WARMUP_OBSERVATIONS:
                            # 1) Clone confirmed pre-shock drift d_{t-1}
                            drift_ctrl = det["prev_drift"].clone()
                            spike = torch.sigmoid(
                                (z - group["spike_threshold"]) / group["spike_temp"]
                            )
                            gate = (
                                1.0
                                - self._MAX_SPIKE_ATTEN
                                * rob
                                * (1.0 - drift_ctrl)
                                * spike
                            ).clamp(self._GATE_FLOOR, 1.0)

                            # 2) Update decayed one-sided CUSUM S_t & store d_t for t+1
                            pos = z.clamp(min=0.0, max=group["cusum_pos_cap"])
                            det["cusum"] = (
                                group["cusum_decay"] * det["cusum"]
                                + pos
                                - group["cusum_allowance"]
                            ).clamp_min(0.0)
                            next_drift = torch.sigmoid(
                                (det["cusum"] - group["cusum_threshold"])
                                / group["drift_temp"]
                            )
                            det["prev_drift"].copy_(next_drift)

                        # 3) Causal EWMA baseline update using d_{t-1}
                        spike_freeze = (
                            (1.0 - spike) if group["freeze_ewma_on_spike"] else 1.0
                        )
                        alpha = (group["baseline_alpha"] * spike_freeze) + (
                            group["drift_alpha"] * drift_ctrl
                        )
                        delta = (x - det["mean"]).clamp(-3.0 * std, 3.0 * std)
                        det["mean"].add_(alpha * delta)
                        det["var"].mul_(1.0 - alpha).add_(
                            alpha * delta.square()
                        ).clamp_(min=group["var_floor"])
                        det["obs"] += 1
                    c_val = float(det["cusum"].item())

            d_val, g_val = float(drift_ctrl.item()), float(gate.item())
            self.last_gate, self.last_drift = g_val, d_val
            self.total_opt_steps += 1
            self.gate_sum += g_val
            self.min_gate = min(self.min_gate, g_val)
            self.max_cusum = max(self.max_cusum, c_val)
            if rob > 0.0 and g_val < 0.85:
                self.spike_trigger_steps += 1
            if rob > 0.0 and d_val > 0.50:
                self.drift_trigger_steps += 1

            beta1_eff = beta1 * (1.0 - group["max_drift_mom_drop"] * rob * drift_ctrl)
            gate_sq = gate.square()

            for p, g, st in active:
                st["step"] += 1
                step = int(st["step"])
                m, v = st["exp_avg"], st["exp_avg_sq"]
                g_f = g * gate_sq.to(g.dtype)
                b1 = beta1_eff.to(m.dtype)

                m.mul_(b1).add_(g_f * (1.0 - b1))
                v.mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)

                b1c = (1.0 - (b1 ** step)).clamp_min(self._EPS_DET)
                b2c = max(1.0 - (beta2 ** step), self._EPS_DET)
                m_hat, v_hat = m / b1c.to(m.dtype), v / b2c
                upd = (m_hat / (v_hat.sqrt() + eps)) * gate.to(m.dtype)

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(upd.to(p.dtype), alpha=-lr)
        return loss
```

---

## Quick Start

```python
import torch
from adacusum import AdaCUSUM

model = ...  # Any PyTorch Transformer, CNN, ViT, or Detection backbone

# Drop-in replacement for AdamW (pair with standard Clip(1.0) for best overall stability)
optimizer = AdaCUSUM(
    model.parameters(),
    lr=5e-5,
    betas=(0.9, 0.999),
    weight_decay=0.01,
    robustness=1.0,
    preset="nonstationary",  # Use "stationary" for strictly clean i.i.d. fine-tuning
)

for batch in train_loader:
    optimizer.zero_grad(set_to_none=True)
    loss = compute_loss(model, batch)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

print(optimizer.get_telemetry_summary())
```

---

## Benchmark Results (5 Paired Seeds)

All evaluations use five paired random seeds ($\{42, 123, 777, 2024, 2025\}$) under identical minibatch ordering and corruption masks, with Benjamini–Hochberg FDR-corrected paired $t$-tests ($p_{\text{FDR}}$) and exact Pitman–Morgan paired variance equality tests ($p_{\text{PM,FDR}}$, $df = 3$).

### Non-Stationary Corrupted-Shard Stress Benchmarks (5 Seeds)

| Optimizer | Best Acc (%) ↑ | Last Acc (%) ↑ | Worst Acc (%) ↑ | Macro-F1 ↑ | Noisy Mem (%) ↓ | Acc CV (%) ↓ | $p_{\text{FDR}}$ (Mean) | $p_{\text{PM,FDR}}$ (Var) | Time (s/ep) | VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AdaCUSUM** | **87.23 ± 0.34** | **87.23 ± 0.34** | **86.88** | **0.8723** | **19.59** | **0.39** | -- | -- | 114.6 | 4148.7 |
| AdaCUSUM-R0 | 82.22 ± 3.42 | 82.17 ± 3.42 | 78.66 | 0.8216 | 22.61 | 4.15 | 0.0306* | 0.0033* | 114.6 | 4158.8 |
| AdamW | 82.22 ± 3.43 | 82.16 ± 3.43 | 78.63 | 0.8215 | 22.61 | 4.17 | 0.0306* | 0.0033* | 111.7 | 4158.9 |
| AdaBelief | 82.20 ± 3.40 | 82.20 ± 3.40 | 78.73 | 0.8214 | 22.86 | 4.13 | 0.0306* | 0.0033* | 113.2 | 4158.4 |
| Yogi | 76.92 ± 3.65 | 76.92 ± 3.65 | 72.68 | 0.7690 | 26.09 | 4.75 | 0.0074** | 0.0033* | 114.7 | 4158.5 |
| SGD | 76.36 ± 3.67 | 75.76 ± 4.83 | 71.09 | 0.7634 | 26.63 | 4.81 | 0.0074** | 0.0033* | 110.6 | 3904.2 |
| SAM | 75.17 ± 5.49 | 75.17 ± 5.49 | 68.06 | 0.7510 | 29.02 | 7.31 | 0.0144* | 0.0022* | 187.6 | 4411.6 |
| Lion | 73.28 ± 8.16 | 70.14 ± 9.48 | 61.99 | 0.7250 | 29.13 | 11.14 | 0.0283* | 0.0014* | 110.6 | 3903.3 |
| RAdam | 68.79 ± 3.16 | 68.79 ± 3.16 | 64.75 | 0.6876 | 33.71 | 4.59 | 0.0014** | 0.0033* | 113.0 | 4157.8 |

| Optimizer | Best PPL ↓ | Last PPL ↓ | Worst PPL ↓ | Tok Acc (%) ↑ | PPL $\sigma^2$ ↓ | PPL CV (%) ↓ | $p_{\text{FDR}}$ (Mean) | $p_{\text{PM,FDR}}$ (Var) | Time (s/ep) | VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AdaCUSUM** | **18.12 ± 0.08** | **18.13 ± 0.10** | **18.22** | **44.68** | **0.0064** | **0.44** | -- | -- | 222.2 | **10276.6** |
| AdaBelief | 19.30 ± 0.87 | 19.49 ± 0.86 | 20.78 | 44.31 | 0.7573 | 4.51 | 0.0314* | 0.0013* | 207.9 | 10276.6 |
| AdaCUSUM-R0 | 19.35 ± 0.83 | 19.50 ± 0.80 | 20.76 | 44.31 | 0.6825 | 4.27 | 0.0260* | 0.0013* | 212.1 | 10276.6 |
| AdamW | 19.35 ± 0.83 | 19.50 ± 0.80 | 20.76 | 44.31 | 0.6832 | 4.27 | 0.0260* | 0.0013* | 203.5 | 10276.6 |
| Lion | 19.43 ± 0.87 | 19.84 ± 1.27 | 20.79 | 44.21 | 0.7504 | 4.46 | 0.0260* | 0.0013* | 201.6 | 9801.9 |
| Yogi | 21.55 ± 0.57 | 21.61 ± 0.56 | 22.48 | 42.58 | 0.3234 | 2.64 | 0.0004*** | 0.0024* | 212.5 | 10276.6 |
| SAM | 22.54 ± 1.40 | 22.57 ± 1.39 | 24.99 | 42.57 | 1.9480 | 6.19 | 0.0047** | 0.0007* | 383.2 | 10751.3 |
| SGD | 23.24 ± 2.78 | 26.25 ± 3.03 | 28.12 | 41.98 | 7.7422 | 11.98 | 0.0260* | 0.0003* | 199.6 | 9801.9 |
| RAdam | 25.00 ± 0.34 | 25.02 ± 0.34 | 25.50 | 41.08 | 0.1135 | 1.35 | <0.0001*** | 0.0031* | 206.8 | 10276.6 |

---

### Controlled Clipping & Adaptive Spike-Mitigation Complementarity (GPT-2 Small / WikiText-2 Test Split, 5 Seeds)

| Configuration | Best PPL ↓ | Worst PPL ↓ | PPL $\sigma^2$ (CV%) ↓ | Clean Clip (%) | Clean SPC Gate | Shard SPC Gate | Shard Eff. Scale ($m_t$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AdaCUSUM + Clip(1.0)** | **17.42 ± 0.02** | **17.44** | **0.0003 (0.09%)** | 100.0% | 0.979 | **0.481** | **0.002** |
| AdamW + Clip(1.0) | 17.45 ± 0.03 | 17.48 | 0.0010 (0.18%) | 100.0% | 1.000 | 1.000 | 0.009 |
| AdamW + AutoClip($p=10$) | 17.64 ± 0.03 | 17.67 | 0.0011 (0.19%) | 57.8% | 1.000 | 1.000 | 0.021 |
| AdamW + ZClip($z=2.5$) | 17.65 ± 0.03 | 17.68 | 0.0012 (0.20%) | 1.5% | 1.000 | 1.000 | 0.025 |
| **AdaCUSUM (clip=20.0)** | 17.71 ± 0.07 | 17.79 | 0.0049 (0.40%) | 0.0% | 0.990 | **0.359** | 0.029 |
| AdamW (clip=20.0) | 18.94 ± 0.81 | 20.31 | 0.6558 (4.27%) | 0.0% | 1.000 | 1.000 | 0.253 |

> **Key Insight:** Once `Clip(1.0)` normalizes every gradient to unit norm, magnitude-only clippers are blind to reversed-token directions (passing corrupted shards at full post-clip weight, `0.009`). AdaCUSUM's direction-aware innovation ($\|g_t - \bar{m}_{t-1}\|^2$) still catches corrupted shards (`Shard SPC Gate = 0.481`), cutting post-clip shard ingestion by an additional $4.5\times$ (`0.002`) and winning **5/5 paired seeds** over `AdamW + Clip(1.0)` with **$3.3\times$ lower variance**.

---

### Stationary Multi-Modal Benchmarks & Cross-Modal Rank Synthesis (5 Seeds)

| Benchmark (Backbone) | Metric | **AdaCUSUM** | AdamW | AdaBelief | SAM | Lion | Key Stationary Takeaway |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **AG News 10%** (BERT-base) | Clean Acc (%) ↑ | 93.30 ± 0.04 | 93.32 ± 0.11 | **93.37** | 93.19 | 93.29 | Lowest top-tier single-pass noisy mem ($5.11\%$); $3\times$ tighter CV than AdamW |
| **AG News 30%** (BERT-base) | Clean Acc (%) ↑ | 92.39 ± 0.05 | 92.44 ± 0.11 | **92.48** | 92.36 | 92.38 | Lowest overall CV ($0.05\%$); lowest single-pass noisy mem ($5.22\%$) |
| **ImageNet-100** (ConvNeXt-Tiny) | Top-1 Acc (%) ↑ | 88.08 ± 0.37 | 88.05 ± 0.34 | **88.45** | 88.28 | 86.59 | Zero-harm parity $+$ flatter basin (`461.9` vs. `472.1` AdamW, `477.5` AdaBelief); $49\%$ faster than SAM |
| **CIFAR-100 20%** (DeiT-Small) | Clean Acc (%) ↑ | 82.21 ± 0.41 | 82.34 ± 0.52 | **83.21** | 82.82 | 80.50 | Flattest top-tier basin (`354.7` vs. `377.0` AdaBelief); parity with AdamW; $42.8\%$ faster than SAM |
| **CIFAR-100 40%** (DeiT-Small) | Clean Acc (%) ↑ | 72.67 ± 0.50 | 72.87 ± 0.52 | **73.84** | 73.24 | 69.45 | Flattest top-tier basin (`320.3` vs. `343.5` AdaBelief); $35.9\%$ lower variance than AdaBelief |
| **Pascal VOC 2007** (Faster R-CNN) | mAP@50 (%) ↑ | **80.28 ± 0.66** | 80.15 ± 0.61 | 79.17 | 78.99 | 55.79 | **#1 among modern adaptive methods** ($4/5$ vs. AdamW/AdaBelief, $5/5$ vs. SAM/Lion); Lion collapses |
| **Cross-Modal Equal-Weight Rank (6 Datasets)** | Mean Rank ↓ / Worst ↓ | **3.17 / 5 (Minimax #1)** | 3.67 / 6 | **2.67** / 7 | 5.33 / 8 | 6.67 / 9 | **Zero domain collapses; 35 total BH-FDR wins** |

---

### Mechanistic Ablation & Hyperparameter Sensitivity (DistilBERT / IMDB 50K, 5 Seeds, `clip=1.0`)

| Configuration | Test Acc (%) ↑ | Worst Acc (%) ↑ | Noisy Mem (%) ↓ | Spike Trig (%) | Drift Trig (%) | $p_{\text{PM,FDR}}$ vs. Ref. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full AdaCUSUM (Ref.: $\tau_{\text{spike}}=2.0, \gamma_{\text{decay}}=0.90$)** | **87.74 ± 0.17** | 87.51 | **21.26** | 1.64% | 13.68% | -- |
| AdaCUSUM-R0 (Spike Off, Drift Off; $\equiv$ AdamW) | 87.66 ± 0.17 | 87.42 | 21.56 | 0.00% | 0.00% | 0.9236 |
| AdaCUSUM (Drift-Only, Spike Off) | 87.71 ± 0.15 | **87.54** | 21.70 | 0.00% | 12.65% | 0.8259 |
| AdaCUSUM (Spike-Only, Drift Off) | 83.48 ± 3.42 | 80.13 | 21.91 | **67.43%** | 0.00% | **0.0024*** |
| Full AdaCUSUM ($\tau_{\text{spike}}=1.5$) | 87.71 ± 0.14 | 87.51 | 21.46 | 9.72% | 15.28% | 0.6934 |
| Full AdaCUSUM ($\tau_{\text{spike}}=3.0$) | 87.73 ± 0.16 | 87.53 | 21.30 | 0.27% | 12.89% | 0.7909 |
| Full AdaCUSUM ($\gamma_{\text{decay}}=0.50$) | 87.60 ± 0.09 | 87.50 | 21.57 | 3.68% | 1.60% | 0.6934 |
| Full AdaCUSUM ($\gamma_{\text{decay}}=0.98$) | 87.56 ± 0.20 | 87.26 | 22.42 | 0.68% | 58.18% | 0.6934 ($p_{\text{FDR}}=0.0221$*) |

---

## Visual Diagnostics

Place the finalized 300-DPI paper figures in `figures/` to render the live telemetry, five-seed stability, Pareto efficiency, and ablation diagnostics directly on GitHub:

| Live Causal SPC Telemetry (`GPT-2 Small`) | Five-Seed Stability (`GPT-2 Small / WikiText-2`) |
| :---: | :---: |
| ![Live SPC Telemetry on GPT-2 Small](figures/telemetry_adacusum_gpt2.png) | ![5-Seed Stability on GPT-2 Small](figures/stability_gpt2_ppl.png) |

| Runtime–Quality Pareto Frontier (`GPT-2 Small`) | Mechanistic Ablation & Sensitivity (`IMDB 50K`) |
| :---: | :---: |
| ![Pareto Efficiency on GPT-2 Small](figures/pareto_gpt2_ppl.png) | ![Ablation Stability Boxplot](figures/ablation_stability_boxplot.png) |

---

## Repository Structure

This repository hosts all **8 self-contained experimental notebooks** and **9 verified 5-seed JSON result logs** covering all **$440$ runs** reported in the manuscript:

```text
AdaCUSUM/
├── Exp1_AGNews_BERT_Noise_and_Calib.ipynb                   # Sec. 5.1 & 5.7.2: BERT-base / AG News (10%/30% noise + calib.)
├── Exp1. agnews_metrics_5seeds_causal_v9.json               # Raw 5-seed metrics (90 runs, 9 optimizers x 2 noise levels)
├── Exp1. agnews_calibration_5seeds_causal_v9.json           # Raw 5-seed calibration verification (10 runs)
├── Exp2_ImageNet100_ConvNeXt_Clean.ipynb                    # Sec. 5.2: ConvNeXt-Tiny / ImageNet-100 clean scalability
├── Exp2. imagenet100_metrics_causal_5seeds_v4.json          # Raw 5-seed metrics (45 runs)
├── Exp3_CIFAR100_DeiT_VisionNoise.ipynb                     # Sec. 5.3: DeiT-Small / CIFAR-100 (20%/40%, homogeneous math_sdp)
├── Exp3. cifar100_deit_noise_5seeds_causal_v4_homog.json    # Raw 5-seed metrics (90 runs)
├── Exp4_PascalVOC_FasterRCNN_Detection.ipynb                # Sec. 5.4: Faster R-CNN / Pascal VOC 2007 object detection
├── Exp4. detection_metrics_causal_5seeds_v5.json            # Raw 5-seed metrics (45 runs)
├── Exp5_IMDB50K_DistilBERT_NonStatStress.ipynb              # Sec. 5.5: DistilBERT / IMDB 50K non-stationary stress
├── Exp5. imdb_nonstationary_9opts_5seeds_causal_v3.json     # Raw 5-seed metrics (45 runs)
├── Exp6_GPT2_WikiText2_NonStatStress.ipynb                  # Sec. 5.6.1–5.6.3: GPT-2 Small / WikiText-2 non-stationary LM
├── Exp6. gpt2_wikitext2_9opts_5seeds_causal_v3.json         # Raw 5-seed metrics (45 runs)
├── Exp7_GPT2_WikiText2_Clipping_Study.ipynb                 # Sec. 5.6.4: GPT-2 Small vs. Clip(1.0), AutoClip & ZClip
├── Exp7. gpt2_clipping_comparison_5seeds_v1.json            # Raw 5-seed metrics & clean/shard diagnostics (30 runs)
├── Exp8_IMDB50K_DistilBERT_Ablation.ipynb                   # Sec. 5.7.1: DistilBERT / IMDB 50K ablation & sensitivity
├── Exp8. imdb_ablation_sensitivity_5seeds_causal_v4.json    # Raw 5-seed metrics (40 runs, 8 configurations)
├── adacusum/
│   ├── __init__.py
│   └── adacusum.py                                          # Standalone causal AdaCUSUM optimizer (Algorithm 1)
├── figures/                                                 # Publication-ready 300-DPI PNG figures
├── assets/
│   └── adacusum_flowchart.png                               # Algorithm flowchart
├── LICENSE
└── README.md
```

> **Note on file names:** The raw JSON logs currently contain a space after the experiment prefix (e.g., `Exp1. agnews_...`). To avoid broken links on GitHub, either rename them to remove the space (e.g., `Exp1.agnews_...`) or URL-encode the space as `%20` in the links above. The links in the "Reproducible Notebooks" table already use `%20`.

---

## Citation

If you find **AdaCUSUM** or this multi-modal non-stationary benchmark suite useful in your research, please cite:

```bibtex
@article{abdian2026adacusum,
  title   = {AdaCUSUM: Adaptive Cumulative Sum Optimization for Drift-Aware and Spike-Resilient Deep Learning},
  author  = {Abdian, Ali Zeydi and others},
  journal = {Manuscript under review},
  year    = {2026},
  url     = {https://github.com/Aliyar4061/AdaCUSUM}
}
```

---
## 💻 Environment & Hardware

### 🖥️ System Requirements
- **OS:** Linux (Ubuntu 20.04+), Windows 10/11
- **Python:** 3.8 – 3.10  
- **CUDA:** 11.7 or 11.8 (required for GPU training)  
- **GPU:** NVIDIA RTX 3060 (12 GB VRAM) minimum; RTX 3090 / GPU T4 x2 / P100 recommended for full reproduction  
- **RAM:** 32 GB or higher  

### 🛠️ Software Dependencies
All required packages are listed in `requirements.txt`. Core libraries include:
- `torch>=2.0.0`, `torchvision>=0.15.0`
- `transformers>=4.30.0` (for BERT/DistilBERT)
- `timm>=0.9.0` (for DeiT models)
- `scipy`, `scikit-learn`, `pandas`, `numpy` (for statistical testing & metrics)
- `matplotlib`, `seaborn` (for visualization)

---

## 📥 Installation

Clone the repository and install dependencies:

```bash
git clone [https://github.com/Aliyar4061/AdaCUSUM.git](https://github.com/Aliyar4061/AdaCUSUM.git)
cd /AdaCUSUM
pip install -r requirements.txt




## License

This project is released under the **MIT License**. See the [LICENSE](LICENSE) file for details.
