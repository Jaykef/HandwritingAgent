# HandwritingAgent

Official code implementation of [**HandwritingAgent: Language-Driven Handwriting Synthesis in Scalable Vector Space**](https://arxiv.org/abs/2606.18788). HandwritingAgent is a language-driven handwriting synthesis agent that can discretely generate natural, style-consistent handwriting sequences by reasoning over glyph structures, stroke geometry, and writing dynamics of a target handwriting style in natural language. Given a reference handwriting style image, conditioned on texts in either conversational and non-conversational modes, HandwritingAgent can synthesize diverse handwriting styles across multiple scripts and tasks, including Latin, logographic, and symbolic expressions, without the need for task-specific training.

<img width="1540" height="811" alt="figure_3" src="https://github.com/user-attachments/assets/8db86030-eedf-4d03-8438-bf4eb36f71a3" />

## Installation

Python 3.10 or later is recommended.

```bash
git clone https://github.com/Jaykef/HandwritingAgent.git
cd HandwritingAgent
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

Export your OpenAI API key:

```bash
export OPENAI_API_KEY=YOUR_OPENAI_API_KEY
```

## Quick start

Start the web app:

```bash
python3 web/app.py
```

Access the app at [http://127.0.0.1:8090](http://127.0.0.1:8090) in your browser which should appear as shown in the gif below. The app allows for easy use of the underlying framework providing user-friendly features for generating and previewing diverse handwriting styles.

![demo](assets/hwagent.gif)


## Generate Via code

```python
from core import HandwritingAgent

agent = HandwritingAgent(seed=42)
result = agent.generate(
    text="A calm and modest life",
    style={"path": "samples/einstein.png"},
    mode="non_conversational",
    thinking="low",
    output="output"
)
print(result.svg_path, result.png_path)
```

## Generate Via CLI

Generate handwriting directly from a reference image and target text:

```bash
python3 hwagent.py \
  --text "The pursuit of happiness." \
  --style samples/lincoln.png \
  --mode non_conversational \
  --thinking low \
  --output output
```

Generate by batch or range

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

All experiments were done in one notebook: [`experiments/experiments.ipynb`](experiments/experiments.ipynb). The notebook contains the complete workflow from downloading and preprocessing data to evaluating generated samples using respective synthesis methods:

- Experiment 1: Evaluates the agent's synthesis capability on IAM-WORDS and IAM-LINES datasets.
- Experiment 2: Multilingual synthesis evaluation on CASIA-HWDB dataset.
- Experiment 3: Evaluates how well the agent generalizes to handwritten mathematics (CROHME 2014), chemistry (EDU-CHEM), and physics (handwritten lecture notes) expressions.

All experiments require GPU for evaluating and reproducing results. We evaluate with a fixed 250-sample subsets for each experiment. Dataset archives and derived samples remain subject to their original licenses and access terms:

- [IAM Handwriting Database 3.0](https://fki.tic.heia-fr.ch/databases/download-the-iam-handwriting-database) Database (words and lines) for RQ1 
- [CASIA-HWDB1.1](https://nlpr.ia.ac.cn/databases/Download/Offline/CharData/Gnt1.1Test.zip) for Chinese handwriting in RQ2
- [CROHME 2014](https://huggingface.co/datasets/Kitajiang/test2_CROHME2014) for mathematical expressions in RQ3
- [EDU-CHEMC](https://drive.google.com/drive/folders/1e6BVAYWY386B6o1bncb1PC2z9BdMqjiR) and curated [Physics 311](http://spiff.rit.edu/classes/phys311.old/phys311.html) lecture notes for science expressions in RQ3

### Ablation

The ablation script ([`ablation.py`](experiments/ablations/ablation.py)) evaluates the effect of reasoning on synthesis. 
```bash
# With little to no reasoning.
python3 hwagent.py --ablation --subject iam_lines \
  --provider openai --model gpt-5.6-sol --thinking none --range 0-249

# With reasoning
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
  utils/               OpenAI provider, geometry, rendering, fonts, and SVG utilities
web/                   Flask web app
experiments/
  experiments.ipynb    All experiments and evaluation workflows
  Experiment-1/        IAM word/line handwriting imitation
  Experiment-2/        Multilingual handwriting synthesis
  Experiment-3/        Math, chemistry, and physics generation
  ablations/           Script and data for ablation on reasoning
assets/fonts/          Local handwriting and math font assets
output/                Data for generated samples go here
hwagent.py             Supporting HandwritingAgent batch generator
```

## For Ethical Use Only

HandwritingAgent is intended to advance research in handwriting synthesis and support legitimate applications in education, accessibility, and creative tasks. Do not use the framework for forgery, impersonation, signature replication, academic dishonesty, or other fraudulent activities. You are are expected to obtain appropriate consent when imitating an individual's handwriting and disclose the synthetic nature of generated content where authenticity matters. You are solely responsible for ensuring that your use of the code complies with applicable laws and ethical standards.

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
