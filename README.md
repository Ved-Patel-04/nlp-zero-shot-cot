# Zero-shot chain-of-thought in compact Qwen models

NLP course project — Ved Patel, University of South Florida.

Methodological reproduction of Kojima et al. (2022), [Large Language Models are Zero-Shot Reasoners](https://arxiv.org/abs/2205.11916), with prompt wording and model-size extensions. We evaluate Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct on 150 GSM8K and 150 SVAMP questions per model/condition (1,800 predictions). The upstream authors' dataset files and answer_cleansing function are reused; the Qwen inference, sampling, checkpointing and evaluation scripts are standalone.

## Run on Google Colab
Choose a T4 GPU runtime (Runtime > Change runtime type). In a fresh notebook, run:
```python
!git clone https://github.com/Ved-Patel-04/nlp-zero-shot-cot.git
%cd nlp-zero-shot-cot
!pip install -r requirements.txt
```
Then:
```python
!python -u run_experiments.py --n 150 --batch 4 --precision fp16 --output results
!python analyze_results.py --output results
```
For persistence, mount Google Drive and use an output directory on Drive for both commands. Use the same directory and precision to resume. A smaller initial run with --n 30 is a fixed prefix of the full sample. No paid LLM API or fine-tuning is required. If memory is insufficient, lower --batch. The actual run used Tesla T4, FP16, PyTorch 2.14.1+cu130 and Transformers 4.51.3. Do not install bitsandbytes for FP16; 4-bit was not used because the installed quantizer lacked CUDA 13 support. Unrelated preinstalled Colab Gradio/Diffusers dependency warnings did not prevent inference.

## Local GPU
Install CUDA-enabled PyTorch appropriate for your GPU and driver first, then install requirements.txt and run the same two commands. Internet access is required for weights and the original dataset/parser downloads. Both models are loaded sequentially. Actual checkpoint hashes: 1.5B 989aa7980e4cf806f80c7fef2b1adb7bc71aa306; 3B aa8e72537993ba99e69dfaafa59ed015b17504d1. The script records checkpoint revisions; different versions or hardware can affect exact outputs.

## Outputs
- sample.json: sampled identifiers, questions and numerical answers.
- predictions.jsonl: each prompt, rationale, answer continuation, parsed answer, correctness, generation lengths and timing.
- manifest.json: GPU, versions, seed, precision, limits and source hashes.
- accuracy.csv, comparisons.csv, scale.csv: accuracy and paired bootstrap differences.
- disagreements.csv: paired disagreements for manual inspection.
- summary.json and accuracy.png: results and chart.

The analysis uses matched completed items; unparseable outputs count as wrong. Bootstrap intervals use 1,000 paired resamples with seed 42. Generation time sums batch wall time allocated across items; it excludes model loading and downloads.

## Recorded results
| Model | Dataset | Direct | Original CoT | Paraphrased CoT |
|---|---|---:|---:|---:|
| 1.5B | GSM8K | 8.67% | 46.67% | 44.67% |
| 1.5B | SVAMP | 50.67% | 70.67% | 74.00% |
| 3B | GSM8K | 18.67% | 20.67% | 23.33% |
| 3B | SVAMP | 60.00% | 79.33% | 72.00% |

All cells contain 150 examples. The main metric follows the original first-number parser, which can score a correct calculation incorrectly if an operand occurs first. The 128-token rationale budget can also truncate outputs.

Upstream: https://github.com/kojima-takeshi188/zero_shot_cot
