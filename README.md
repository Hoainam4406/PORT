# PORT source release

PORT is a diagnostic benchmark for persona-conditioned temporal recommendation. This release contains the code for preprocessing, model training, evaluation, and auditing. The product snapshots, generated interaction labels, and text embeddings are supplied separately. See [MATH.md](MATH.md) for the model, experimental controls, preprocessing, and evaluation definitions.

## Environment and input files

Use Python 3.11 or 3.12 and install the dependencies with:

    python -m pip install -r requirements.txt

The original neural experiments used PyTorch 2.6.0 with CUDA 12.4. Use a CUDA-enabled PyTorch build for the closest reproduction of that setting. Seed values are fixed in the scripts. Hardware, library versions, and floating-point behavior can affect training results.

Place the separately supplied files in a directory with this structure:

    dataset/
      T-shirt/{static_products.csv,dynamic_products.csv}
      Wireless-mouse/{static_products.csv,dynamic_products.csv}
      Milk/{static_products.csv,dynamic_products.csv}
      Wireless-headphone/{static_products.csv,dynamic_products.csv}
      interactions_v4.parquet
      product_text_embeddings.npz

The dataset is at [Nam2452110/PORT](https://huggingface.co/datasets/Nam2452110/PORT)

The embedding archive must contain the original product IDs and their corresponding 64-dimensional vectors in the product_ids and embeddings arrays. The interaction file contains the archived synthetic labels and generating probabilities. See [manifest.json](manifest.json) for original input checksums. For example, on Windows, use Get-FileHash with the SHA256 algorithm to check an input file.

By default, scripts look for dataset/ at the source-release root and write outputs there. Set PORT_DATA_DIR to the absolute path of the external input directory and PORT_RUN_DIR to a fresh writable directory to isolate an experiment run. For example, in PowerShell:

    $env:PORT_DATA_DIR = 'C:\path\to\dataset'
    $env:PORT_RUN_DIR = 'C:\path\to\port-output'

## Reproduce the evaluation from archived labels

Run these commands from the source-release root in order:

    python src/synth/verify_interactions.py <path-to-interactions_v4.parquet>
    python pipeline/stages_1_3.py
    python pipeline/stages_4_7.py
    python pipeline/run_e0.py

The first two pipeline scripts build the point-in-time data and the product-disjoint feature splits. The last script trains PORT and its four controls, saves test predictions, and writes artifacts/s8_registry/result.json. The expected test split is 23,163 interactions across 611 products, including 1,348 clicks. Test Oracle ROC-AUC, computed from the original generating probabilities, is 0.9137570213781795. The full-dataset oracle is a separate diagnostic.

After E0, these scripts reproduce the paper's additional comparisons:

| Command | Output |
|---|---|
| python pipeline/run_ablations.py | Feature removals, freshness filtering, and LightGBM |
| python pipeline/run_ablation_no_direct_signals.py | Removal of selected direct dynamic signals |
| python pipeline/run_dynamic_interventions.py | Date-shift and frozen-state comparisons |
| python pipeline/run_architecture_ablations.py | Alternative fusion architectures |
| python pipeline/build_dynamic_sequences.py followed by python pipeline/run_dynamic_ablations.py | Compare the five product-history encoders |
| python pipeline/data_quality_audit.py | Data quality, split drift, and leakage-related checks |
| python pipeline/dynamic_clarity_audit.py | Within-product variation and point-in-time volatility |
| python pipeline/leakage_audit.py | Additional leakage controls |

The optional nonlinear-label and hard-mode diagnostics are retained in pipeline/. Build the dynamic sequences before running run_hard_modes.py. Generated outputs, checkpoints, and reports belong in the run directory and are excluded from version control.

## Regenerate the labels

The generator implementation and prompts are in [src/synth/slm_interaction_engine.py](src/synth/slm_interaction_engine.py). Exact regeneration requires the original src/data/dataset_loader.py and the raw inputs used by that loader. That module was absent from the supplied source. The archived-label evaluation above can run independently of it. Once the original loader is available, install transformers and run:

    python -m src.synth.slm_interaction_engine --data-dir <raw-data-directory> --output <output-parquet>

The generator uses Qwen/Qwen2.5-3B-Instruct. The prompts retain their original Vietnamese wording because changing them could change the labels. An immutable checkpoint revision was not recorded in the available source. Exact regeneration of the precomputed text embeddings also requires their original construction code and settings, which were not present in the supplied source.
