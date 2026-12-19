# Missing fall support in federated learning: low prevalence and elderly clients (SisFall)

Muhammad Ahmad, December 2026. Code and raw numbers are in this folder (RUN.md has the exact commands).

## Question
Shao et al. (IEICE Trans. Fundamentals, 2026, "Objective Mismatch in Federated Learning under Missing Class Support") show that FedAvg converges with a bias floor when some clients have no fall data, and that a server-side step on a few held fall windows (SC-FedAvg) lowers that floor. Their SisFall test uses young adults at a fall prevalence of about 0.34. The paper names two things it did not cover: free-living prevalence (about 0.01) and the elderly subject groups. I asked two questions. Does the picture hold when falls are rare? What happens when real elderly clients, who have no fall trials at all, join the federation?

## Setup
I followed the paper's Sec. 4.4 protocol: 2 s windows, 54 features, 23 young-adult clients, a logistic model, FedAvg (R=300, E=5), 5 seeds. Training falls were subsampled to prevalences of 0.10, 0.03 and 0.01, and test sets were left as they are. In Exp 2, 14 elderly clients with no falls join 22 young clients, and the model is tested on SE06, the only elderly subject who performed falls. eta_s and the batch size are my own choices, since the paper does not give them. Everything ran on a laptop CPU in about 30 minutes.

## Results (mean ± std, 5 seeds; rho = missing mass)

Exp 1. Test fall recall, with average precision (AUCPR) in brackets

| train prevalence | rho | FedAvg | LocalReweight | SC-FedAvg |
|---|---|---|---|---|
| native (0.42) | 0.0 | 0.631 (0.836) | 0.646 (0.834) | 0.664 (0.826) |
| native (0.42) | 0.8 | 0.395 (0.825) | 0.571 (0.825) | 0.543 (0.806) |
| 0.10 | 0.0 | 0.381 (0.829) | 0.647 (0.834) | 0.540 (0.806) |
| 0.01 | 0.0 | 0.067 (0.819) | 0.647 (0.824) | 0.407 (0.774) |
| 0.01 | 0.8 | 0.056 (0.817) | 0.441 (0.808) | 0.395 (0.769) |

False-alarm rate at native prevalence, rho=0: FedAvg 0.089, SC-FedAvg 0.144.

Exp 2. Elderly clients join (natural rho = 0.22)

| federation | method | SE06 fall recall | elderly ADL false alarms |
|---|---|---|---|
| young only | FedAvg | 0.590 | 0.113 |
| young + elderly | FedAvg | 0.476 | 0.077 |
| young + elderly | LocalReweight | 0.575 | 0.103 |
| young + elderly | SC-FedAvg (young server falls) | 0.478 | 0.089 |

The recall-vs-rho plot for every prevalence is in fig_recall_vs_rho.svg.

## What the numbers say, without interpretation
- At the paper's prevalence, the FedAvg recall drop with rho reproduces, and it is larger here: 0.631 to 0.395.
- SC-FedAvg raises recall at every setting tested, but it also raises false alarms, and its AUCPR is slightly lower.
- LocalReweight helped here. This differs from the paper's Table 1.
- AUCPR stays between about 0.81 and 0.84 for FedAvg in every cell, while recall at threshold 0.5 moves a lot.
- Fall-free elderly clients lower recall on the elderly faller by 0.11. Server falls from a young adult did not recover it.

## Limits
- One dataset, a linear model and 5 seeds.
- My fall fraction is 0.42, against the paper's 0.34, so the labelling differs a little.
- eta_s is assumed.
- The elderly fall test is a single subject (SE06, a judo expert).
- There is no threshold-tuned baseline yet.
- No Wi-Fi CSI corpus with falls and subject IDs was available without registration, so the device-free case is untested.

## Interpretation

My reading is that the low-prevalence loss is mostly a threshold problem, not a ranking one. At 1% falls FedAvg catches only 7% of falls, yet its AUCPR stays around 0.82, so the model still ranks falls above daily activity; the 0.5 cut-off is just in the wrong place once the training prior shifts. That would explain why local reweighting, which corrects the prior on each client, recovers most of the recall here, while SC-FedAvg helps less and pays for it with more false alarms.

So a prior or threshold correction looks like a cheap step to try next to SC-FedAvg, not instead of it. I have not run a threshold-tuned baseline yet, so this is a hypothesis.

The elderly result points the same way for the server set: falls from a young adult did not help the one elderly faller. If the server holds a few falls, they probably need to come from the population the model will serve. With one elderly faller in SisFall, I would not lean on this number much.
