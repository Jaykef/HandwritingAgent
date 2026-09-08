# HandwritingAgent

Official code implementation of [**HandwritingAgent: Language-Driven Handwriting Synthesis in Scalable Vector Space**](https://arxiv.org/abs/2606.18788). HandwritingAgent is a language-driven handwriting synthesis agent that can discretely generate natural, style-consistent handwriting sequences by reasoning over glyph structures, stroke geometry, and writing dynamics of a target handwriting style in natural language. Given a reference handwriting style image, conditioned on texts in either conversational and non-conversational modes, HandwritingAgent can synthesize diverse handwriting styles across multiple scripts and tasks, including Latin, logographic, and symbolic expressions, without the need for task-specific training.

<img width="1540" height="811" alt="figure_3" src="https://github.com/user-attachments/assets/8db86030-eedf-4d03-8438-bf4eb36f71a3" />

## Installation

Python 3.10 or newer is recommended. 

```bash
git clone https://github.com/Jaykef/HandwritingAgent.git
cd HandwritingAgent
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

Install the additional evaluation dependencies when reproducing experiments:

```bash
python3 -m pip install -r experiments/requirements.txt
```

Copy `.env.example` to `.env` and configure at least one provider key. You can also just export your keys to supported provider variables: OPENAI_API_KEY, GEMINI_API_KEY, ANTHROPIC_API_KEY.

## Quick start

Start the web app:

```bash
python3 web/app.py
```

Access the app at [http://127.0.0.1:8090](http://127.0.0.1:8090) in your browser which should appear as shown in the image below. The app allows for easy use of the underlying framework providing user-friendly features for generating and previewing diverse handwriting styles.

<img width="1331" height="976" alt="hwagent-web" src="https://github.com/user-attachments/assets/d9945251-f0bc-4013-a280-d0c199bd6761" />


## Generate Via code

```python
from core import HandwritingAgent

agent = HandwritingAgent(seed=42)
result = agent.generate(
    text="A calm and modest life",
    output="test",
    provider="gemini",
    model="gemini-3.6-flash",
    mode="non_conversational",
    input_image={"path": "samples/einstein.png"},
)
print(result.svg_path, result.png_path)
```

## Generate Via CLI

Generate handwriting directly from a reference image and target text:

```bash
python3 hwagent.py \
  --style samples/lincoln.png \
  --text "The pursuit of happiness." \
  --provider gemini \
  --model gemini-3.6-flash \
  --thinking low \
  --output output
```

Generate batched or ranged samples:

```bash
python3 hwagent.py --subject iam_words --range 0-9
python3 hwagent.py --subject iam_lines --range 0-9
python3 hwagent.py --subject chinese --range 0-9
python3 hwagent.py --subject math --range 0-9
python3 hwagent.py --subject physics --range 0-9
python3 hwagent.py --subject chemistry --range 0-9
```

Use `python3 hwagent.py --help` to view all available options.

## Experiments

All experiments were done in one notebook: [`experiments/experiments.ipynb`](experiments/experiments.ipynb). The notebook contains the complete workflow from downloding and preprocessing data to evaluating generated samples using respective synthesis methods:

- Experiment 1: Evaluates the agent's synthesis capability on IAM-WORDS and IAM-LINES datasets.
- Experiment 2: Multilingual synthesis evaluation on CASIA-HWDB dataset, with qualitative .
- Experiment 3: Evaluates how well the agent generalize to handwritten mathematics (CROHME 2014), chemistry (EDU-CHEM), and physics (handwritten lecture notes) expressions.

We recommend running experiments in Google Colab since some evaluations require GPU for reproducing reported results. We evaluate with a fixed 250-sample subsets for each experiment. Dataset archives and derived samples remain subject to their original licenses and access terms:

- [IAM Handwriting Database 3.0](https://fki.tic.heia-fr.ch/databases/download-the-iam-handwriting-database) Database (words and lines) for RQ1 
- [CASIA-HWDB1.1](https://nlpr.ia.ac.cn/databases/Download/Offline/CharData/Gnt1.1Test.zip) for Chinese handwriting in RQ2
- [CROHME 2014](https://huggingface.co/datasets/Kitajiang/test2_CROHME2014) for mathematical expressions in RQ3
- [EDU-CHEMC](https://drive.google.com/drive/folders/1e6BVAYWY386B6o1bncb1PC2z9BdMqjiR) and curated [Physics 311](http://spiff.rit.edu/classes/phys311.old/phys311.html) lecture notes for science expressions in RQ3

Supporting baseline utilities are available under `experiments/methods/`. Existing aggregate results are stored in `experiments/results/`.

## Experiments

All experiments were done in one notebook: [`experiments/experiments.ipynb`](experiments/experiments.ipynb). The notebook contains the complete workflow from downloding and preprocessing data to evaluating generated samples using respective synthesis methods:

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

## Outputs

generated ouput files inlcude the following:

- `generated.svg`: primary editable handwriting.
- `generated.png`: rasterization of the primary SVG.
- `generated.json`: structured strokes, style, and document metadata.
- `generated_llm_raw.xml`: unprocessed model response.
- `generated_raw_svg.xml`: extracted model-authored SVG.
- `generated_debug*.svg` and `generated_paper*.svg`: inspection and presentation variants.
- `context/`: persisted reference assets of the given sample used as context during synthesis.

## Repo Structure

```text
core/
  pre_synthesis/       Reference processing, segmentation, and context preparation
  synthesis/           Agent orchestration, prompts, SVG parsing, and handwriting models
  post_synthesis/      Composition and output normalization
  utils/               Providers, geometry, rendering, fonts, and SVG utilities
web/                   Flask web app
experiments/
  experiments.ipynb    All experiments and evaluation workflows
  Experiment-1/        IAM word/line handwriting imitation
  Experiment-2/        Multilingual handwriting synthesis
  Experiment-3/        Math, chemistry, and physics generation
  methods/             Supporting baseline generation utilities
  ablations/           Script and data for ablation on reasoning
  data/                Dataset preparation files and fixed subsets
assets/fonts/          Local handwriting and math font assets
outputs/               Frontend generated samples go here
hwagent.py             Supporting HandwritingAgent batch generator
```

## Citation

```bibtex
@article{handwritingagent,
  title   = {HandwritingAgent: Language-Driven Handwriting Synthesis in Scalable Vector Space},
  authors = {Sesay, Jaward and Yu, Yue and Karlsson, Börje F.},
  journal = {arxiv: arXiv:2606.18788},
  url     = {https://arxiv.org/abs/2606.18788},
  year    = {2026}
}
```

## License
MIT
