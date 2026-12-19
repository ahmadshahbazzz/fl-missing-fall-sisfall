# Shao outreach mini-experiment: missing-class FL on SisFall

Paper: X. Shao, A. Otani, K. Yamakawa, Y. Hirasuka, C. Wai Shiang, "Objective Mismatch in Federated Learning under Missing Class Support", IEICE Trans. Fundamentals, vol. E109-A, no. 11, pp. 1811-1820, 2026. doi:10.1587/transfun.2026EAP1060. Read from the J-STAGE PDF on 20 Dec 2026.

Open items taken from the paper:
- Sec. 1: real deployments can have fall prevalence of about 0.01, but "our experiments evaluate the moderate regime (pi* ~ 0.34 on SisFall)".
- Remark 9: "Broader subject coverage (extending to the SE and SF demographic groups) ... remain important future work."

## Run
```
# data: SisFall v1.0, Kaggle mirror kushajm/sisfall-dataset-fall-detection (4505 trial files)
kaggle datasets download -d kushajm/sisfall-dataset-fall-detection --unzip
OMP_NUM_THREADS=8 /usr/bin/python3 mcfl_sisfall.py /path/to/SisFall_dataset   # ~30 min, Mac CPU, numpy only
/usr/bin/python3 make_figure.py
```
Python 3.9.6, numpy 2.0.2. `mcfl_sisfall.py` runs a self-check (gradient vs finite differences, metric sanity) before anything else. It caches windows in `sisfall_windows.npz` (19 MB, deleted after the run).

Note: the native-prevalence label in `exp1_raw.csv` was relabelled from the per-seed number to "native" after the run. The script now writes "native" directly; nothing else changed.

## Protocol (same as paper Sec. 4.4 unless noted)
2 s windows, 1 s stride, 54 features (mean, std, min, max, RMS, mean |x| for each of 9 channels). Every window from a fall trial counts as a fall window. Clients SA01-SA23, with an 80/20 per-client split by trial. Binary logistic model, FedAvg with R=300, E=5 local steps, batch 32, eta=0.05, L2=1e-3. Seeds {42, 123, 2024, 7, 31}. SC-FedAvg uses n_s=20 server fall windows and one server gradient step per round.

What I had to assume, or changed from the paper:
- eta_s is not given in the paper, so eta_s=0.05 here. Batch size is not given either, so 32.
- Features are z-scored with federation training statistics.
- The fall fraction comes out at 0.42 here, against the paper's 0.34. The paper's exact labelling or windowing may differ.
- Exp 1 takes server windows from SE06, the only elderly subject who did falls, because all 23 SA subjects are in the federation. Exp 2 takes them from SA23, which is then held out.
- Exp 1, low prevalence: fall windows in the training split are randomly subsampled to pi = 0.10 / 0.03 / 0.01 before withholding. Test sets keep their native prevalence.
- Exp 2: SA01-SA22 plus 14 elderly clients (SE01-SE15 without SE06). The elderly clients have no fall trials, so their missing support is natural rather than imposed. Tested on SA test splits, SE ADL test splits (false alarms) and all SE06 fall windows (recall).

## Outputs
- `exp1_raw.csv`, `exp1_summary.csv`: prevalence x rho x method, mean ± std over 5 seeds
- `exp2_raw.csv`, `exp2_summary.csv`: elderly clients
- `fig_recall_vs_rho.svg`: fall recall vs rho, one panel per training prevalence
- `run.log`
