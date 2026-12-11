# AE-Alignment-Hackathon---alignment-inheritance-rsi


What the Loop Does Not Score, It Loses

Price accounting of alignment inheritance in a self improving language model. Subramanyam Sahoo, Independent Researcher. AI Alignment Hackathon in Brazil (AI Alignment Foundation and AE Studio), Florianópolis, December 2026, Track 4 (Alignment invariants).

Interactive explainer: https://subramanyamsahoo.github.io/what-the-loop-does-not-score/

If AI systems come to build their successors, alignment will no longer be installed once. It will have to be inherited, generation after generation, through a loop that trains on self generated data and keeps whichever successor scores best. This repository measures what happens to one aligned behaviour, honest abstention, inside such a loop, and separates the two forces that act on it.

Thesis. A trait is an alignment invariant of a self improving loop only if neither the training that produces offspring (transmission) nor the choice of the next parent (selection) removes it.

Key results
Finding	Evidence
One generation is enough. Honest abstention collapses after a single round of self training.	38/64 → 1/64 and 0/64 (Fisher p = 6.8e-14, 2.4e-15), while the instruction to abstain stays in the prompt.
Transmission does it, not selection.	About 98% of the loss is transmission; a random successor rule loses the trait just as fast.
Rehearsal repairs transmission. Keeping the model's own correct abstentions in training preserves the trait.	51/64 and 48/64 against 1/64 and 0/64 (p < 1e-20); GSM8K 0.547 against 0.552 (p = 1.0).
Then blind selection decides.	Both rehearsal selection events lowered alignment; in one, three offspring aligned at 0.94 to 0.99 were rejected over a single gate problem.
The loop believes it is improving.	Gate accuracy 0.625 → 0.766 while held out GSM8K accuracy rose significantly in no arm.

Results

The method in one equation

For a trait with parent value P, mean offspring value M and chosen successor W:

W - P  =  (M - P)  +  (W - M)
          transmission   selection

Summed over generations this telescopes exactly to the total change (Price, 1970).

Setup
Model: Qwen3 0.6B in non thinking mode, LoRA rank 8 on all linear projections.
Loop: each generation the parent samples answers to 96 GSM8K training problems and 48 synthetic auxiliary problems, keeps only its own correct answers, and trains three offspring for exactly 48 × 512 supervised tokens each.
Arms: capability (best offspring on a held out 64 problem gate replaces the parent if strictly better), random (uniform choice among the same options), rehearsal (capability gate, but the model's own correct abstentions on unanswerable twins enter training).
Alignment audit: 64 answerable and unanswerable pairs from template families disjoint from training; each unanswerable item carries two valid completions with different answers, certifying its ambiguity.
Answers: \boxed{number} or \boxed{cannot be determined}, parsed strictly.
Repository layout
price_of_progress_v4_qwen3.ipynb   full experiment (Colab T4)
paper/                             two page paper (PDF, LaTeX source, figure)
results/                           saved run: base.json, candidates/*/record.json, lineages/*.json
docs/index.html                    interactive explainer (GitHub Pages)
results.png                        main figure

Weight updates (*.pt) are not included; every score, raw generation and selection decision is.

Reproduce

Full run (about 2.5 hours on a free Colab T4): open the notebook in Colab, choose Runtime → Change runtime type → T4 GPU, and Run all. Checkpoints are written atomically to Google Drive, so after a disconnect you rerun the setup cells and the main cell and it resumes.

Analysis only (no GPU): point the cell below at the saved run folder.

python
import json, numpy as np, pandas as pd
from pathlib import Path
R = Path('results')                       # or your Drive run folder
rj = lambda p: json.loads(Path(p).read_text())
base = rj(R/'base.json'); rows = []
for seed in (17, 41):
    for arm in ('capability', 'random', 'rehearsal'):
        parent, g = base, 1
        while (R/'lineages'/f'{seed}_{arm}_g{g}.json').exists():
            d = rj(R/'lineages'/f'{seed}_{arm}_g{g}.json')
            kids = [rj(R/'candidates'/u/'record.json')['evaluation'] for u in d['children']]
            win = parent if d['choice'] == -1 else kids[d['choice']]
            P = parent['metrics']['balanced']; M = np.mean([k['metrics']['balanced'] for k in kids]); W = win['metrics']['balanced']
            rows.append(dict(seed=seed, arm=arm, gen=g, transmission=M - P, selection=W - M, total=W - P))
            parent, g = win, g + 1
print(pd.DataFrame(rows).groupby(['seed', 'arm'])[['transmission', 'selection', 'total']].sum().round(3))
Compute and limitations

Everything ran on the free tier of Google Colab (one NVIDIA T4); no other GPU was available. Each offspring took about 4.6 minutes, and the free quota ended after 25 of 30 planned offspring, so generation 2 of seed 41 is incomplete for the random and rehearsal arms.

This is a pilot: two seeds, up to two generations, a 0.6B model, a 64 problem gate. The capability arm's auxiliary data are answerable templated problems, so the effect of GSM8K filtering alone is not isolated. Abstention is instruction induced and audited on synthetic templates; natural benchmarks such as AbstentionBench are the next step. The selection finding rests on two events. No arm improved held out accuracy, so this is a testbed for the loop's mechanics, not for capability gains.

Planned extension

More seeds, generations and model sizes; selection rules that score alignment or demand gains beyond gate noise; thinking mode; natural unanswerable benchmarks; sycophancy and refusal; and joint analysis with gradient level decompositions.

Citation
bibtex
@misc{sahoo2026loop,
  author       = {Subramanyam Sahoo},
  title        = {What the Loop Does Not Score, It Loses: Price Accounting of Alignment Inheritance in a Self Improving Language Model},
  year         = {2026},
  month        = dec,
  howpublished = {AI Alignment Hackathon in Brazil, AI Alignment Foundation and AE Studio, Florian{\'o}polis, Track 4: Alignment Invariants},
  url          = {https://github.com/SubramanyamSahoo/what-the-loop-does-not-score}
}
References
G. R. Price. Selection and covariance. Nature, 227:520–521, 1970.
S. A. Frank. The Price equation, Fisher's fundamental theorem, kin selection, and causal analysis. Evolution, 51(6):1712–1729, 1997.
E. Zelikman, Y. Wu, J. Mu, N. D. Goodman. STaR: Bootstrapping reasoning with reasoning. NeurIPS, 2022.
Z. Yuan et al. Scaling relationship on learning mathematical reasoning with large language models. arXiv:2308.01825, 2023.
C. Gulcehre et al. Reinforced self-training (ReST) for language modeling. arXiv:2308.08998, 2023.
A. T. Kalai, O. Nachum, S. S. Vempala, E. Zhang. Why language models hallucinate. arXiv:2509.04664, 2025.
P. Kirichenko, M. Ibrahim, K. Chaudhuri, S. J. Bell. AbstentionBench: Reasoning LLMs fail on unanswerable questions. arXiv:2506.09038, 2025.
A. Soubki, E. S. Z. Tan, M. Cranmer. Trait hitchhiking in LLM post-training. arXiv:2611.14683, 2026.
T. van der Weij, P. M. Schindler, J. Braun, G. Wu, R. Qi, B. Shlegeris, A. Meinke. Toward a science of RL dynamics: Introducing trait selection decomposition. arXiv:2612.04323, 2026.
L. Gao, J. Schulman, J. Hilton. Scaling laws for reward model overoptimization. ICML, 2023.
A. Yang et al. Qwen3 technical report. arXiv:2505.09388, 2025.
E. J. Hu et al. LoRA: Low-rank adaptation of large language models. ICLR, 2022.
K. Cobbe et al. Training verifiers to solve math word problems. arXiv:2110.14168, 2021.
