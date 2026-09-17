## Experiments

All experiments were done in one notebook: [`experiments/experiments.ipynb`](experiments/experiments.ipynb). The notebook contains the complete workflow from downloading and preprocessing data to evaluating generated samples using respective synthesis methods:

- Experiment 1: Evaluates the agent's synthesis capability on IAM-WORDS and IAM-LINES datasets.
- Experiment 2: Multilingual synthesis evaluation on CASIA-HWDB dataset, with qualitative .
- Experiment 3: Evaluates how well the agent generalize to handwritten mathematics (CROHME 2014), chemistry (EDU-CHEM), and physics (handwritten lecture notes) expressions.

We recommend running experiments in Google Colab since some evaluations require GPU for reproducing reported results. We evaluate with a fixed 250-sample subsets for each experiment. Dataset archives and derived samples remain subject to their original licenses and access terms:

- [IAM Handwriting Database 3.0](https://fki.tic.heia-fr.ch/databases/download-the-iam-handwriting-database) Database (words and lines) for RQ1 
- [CASIA-HWDB1.1](https://nlpr.ia.ac.cn/databases/Download/Offline/CharData/Gnt1.1Test.zip) for Chinese handwriting in RQ2
- [CROHME 2014](https://huggingface.co/datasets/Kitajiang/test2_CROHME2014) for mathematical expressions in RQ3
- [EDU-CHEMC](https://drive.google.com/drive/folders/1e6BVAYWY386B6o1bncb1PC2z9BdMqjiR) and curated [Physics 311](http://spiff.rit.edu/classes/phys311.old/phys311.html) lecture notes for science expressions in RQ3

Supporting baseline utilities are available under `experiments/methods/`. Existing aggregate results are stored in `experiments/results/`.

### Ablation

The ablation script ([`ablation.py`](experiments/ablations/ablation.py)) evaluates the effect of reasoning on synthesis. 
```bash
# Reasoning-free ablation over the IAM-LINES evaluation subset.
python3 hwagent.py --ablation --subject iam_lines \
  --provider openai --model gpt-5.6-sol --thinking none --range 0-249

# Generate one IAM-WORDS sample for a reasoning-enabled ablation.
python3 hwagent.py --ablation --subject iam_words \
  --provider openai --model gpt-5.6-sol --thinking high --sample 0
```
