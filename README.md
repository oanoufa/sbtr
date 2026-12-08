# sbtr: Nucleotide-resolution HIV-1 subtyping with genomic language models


<img src="figs/readme/sbtr.svg" width="10000">

**sbtr** is a novel genomic language model tool designed for fine-grain HIV-1 subtyping per nucleotide position. By predicting subtypes at high spatial resolution, sbtr detects novel recombinant forms and identifies precise recombination breakpoints rapidly.

## How it works

sbtr processes input sequences through an automated end-to-end pipeline:
1. **Dealign & align**: Input sequences or alignments are dealigned and aligned against an internal HIV-1 reference alignment using [MAFFT](https://mafft.cbrc.jp/alignment/server/index.html).
2. **Genomic language model inference**: Aligned sequences pass through a pre-trained genomic language model that uses [Nucleotide Transformer v3](https://huggingface.co/spaces/InstaDeepAI/ntv3) as a backbone. For each position of the alignment, the model outputs an independent probability (sigmoid) for each subtype. The raw output for one sequence is therefore a 2D array of size (alignment_length, num_subtypes). A value close to 1 in cell i, j means a prediction of subtype j at position i.
3. **Decoding to a 1D label sequence**: The decoder turns this 2D array into a single subtype label per position, using a sliding window:
   * probabilities under a confidence threshold (`0.7`) are set to 0, and positions where no subtype passes the threshold are given a virtual *unknown* (`U`) label;
   * a uniform sliding window of 100 positions, centered on each position, smooths each subtype channel (and the `U` channel);
   * the channel with the highest smoothed value wins, which gives a 1D list of labels at single-nucleotide resolution. Positions before the first and after the last position covered by the sequence are set to `U`.

   Contiguous blocks of identical labels give the subtype regions and breakpoints (`regions_dealigned_<tag>.csv`), and the dominant subtype and composition of the sequence.
4. **CRF comparison & classification**: The 1D label list is compared to a bank of reference 1D label lists, built by running the same model and decoder on 3 sequences of each Circulating Recombinant Form (CRF). For each reference, the matching score is the fraction of positions with the same label, among the positions that are informative in both the query and the reference (references covering too little of the query are discarded). Scores are aggregated per CRF type (best reference of each type), and sbtr finally generates a global subtype assignment (`final_decision`, see below), combining the purity of the sequence, its length, and the best CRF match. An example is given in the readme.



## Installation & setup

sbtr can run in a container (Docker or Apptainer/Singularity) or directly in a local Python environment.

> **Important:** The NTv3 backbone is gated on Hugging Face. Before the first run that downloads its files, you must have access granted and authenticate with an authorized Hugging Face account, using `HF_TOKEN` or `hf auth login`. Instructions for generating a token are available at [Hugging Face documentation](https://huggingface.co/docs/hub/security-tokens). To be granted access to NTv3 models, visit the [Hugging Face NTv3 repository](https://huggingface.co/InstadeepAI/NTv3_pretrained) (it can take a few hours to get access). This applies both to local runs and to `sbtr-fetch-model`. Once the model and backbone files are cached or downloaded locally, no token is needed for subsequent runs.

### Retrieving the container

**Docker:**

```bash
docker pull ghcr.io/oanoufa/sbtr:latest
```

**Apptainer:**

```bash
apptainer pull sbtr.sif docker://ghcr.io/oanoufa/sbtr:latest
```

### Running with Docker

`/path/to/data/input`, `/path/to/data/output`, `HF_TOKEN` and `sequences.fasta` should be updated by the user. sbtr can be tested using the example available in `/sbtr/tests/data/blind_example.fasta`.

```bash
docker run --rm --shm-size=2g \
  -e HF_TOKEN=hf_xxxxxx \
  -v /path/to/data/input:/data/in \
  -v /path/to/data/output:/data/out \
  ghcr.io/oanoufa/sbtr:latest \
  --seq /data/in/sequences.fasta \
  --mafft-bin mafft \
  --tag my_sequences \
  --out-dir /data/out \
  --wto rl \
  --num-cpu 1 \
  --gpu \
  --batch-size 16
```


### Running with Apptainer

`/path/to/data/input`, `/path/to/data/output`, `HF_TOKEN` and `sequences.fasta` should be updated by the user. sbtr can be tested using the example available in `/sbtr/tests/data/blind_example.fasta`.

```bash
apptainer run --nv \
  --env HF_TOKEN=hf_xxxxxx \
  --bind /path/to/tmp:/tmp \
  --bind /path/to/data/input:/data/in \
  --bind /path/to/data/output:/data/out \
  /path/to/sbtr.sif \
  --seq /data/in/sequences.fasta \
  --mafft-bin mafft \
  --tag my_sequences \
  --out-dir /data/out \
  --wto rl \
  --num-cpu 1 \
  --gpu \
  --batch-size 16
```

### Running locally

Install `uv`, Python 3.11, and MAFFT. It requires MAFFT 7.496 or later because it uses `--compactmapout` ([MAFFT documentation](https://mafft.cbrc.jp/alignment/software/addsequences.html)). Ensure the MAFFT executable is available on `PATH`, or supply its path with `--mafft-bin`. Finally, clone or download a release of the repository, then sync the project environment from the repository root:

```bash
pip install uv
uv sync
source .venv/bin/activate
```

Fetch the model and backbone files once to use the model offline afterwards. This operation needs a Hugging Face token with access to the gated backbone (see the Important note at the beginning of this section). The token can be supplied through `HF_TOKEN` or an existing Hugging Face login:

```bash
export HF_TOKEN=hf_...
eval "$(uv run sbtr-fetch-model --dest ./models)"
unset HF_TOKEN
```

`fetch_local_model` prints the resolved model and backbone paths and adds them as variables to the environment ($SBTR_MODEL_DIR and $SBTR_BACKBONE_DIR). sbtr will default to using these paths if they are set. Otherwise, you can also provide the complete paths to the model and backbone using `--model` and `--backbone` when running sbtr. With `--dest ./models`, these paths are `./models/model` and `./models/backbone`. Keep the downloaded files available for inference; the token is not needed when both local paths are provided:

```bash
uv run sbtr \
  --seq ./sequences.fasta \
  --model ./models/model \
  --backbone ./models/backbone \
  --mafft-bin /path/to/mafft \
  --out-dir ./sbtr_output \
  --wto rl \
  --tag local_run \
  --num-cpu 1 \
  --batch-size 16 \
  --gpu
```


## Command line arguments

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--seq` | `str` | *Required* | Path to query sequences or an alignment. Supported formats: FASTA, FASTQ, PHYLIP, and NEXUS. Inputs are dealigned and re-aligned internally. |
| `--out-dir`, `--out_dir` | `str` | `"./sbtr_output"` | Output directory. |
| `--tag` | `str` | `"sbtr"` | Text appended to generated output file names. |
| `--mafft-bin`, `--mafft_bin` | `str` | `"mafft"` | Path to the MAFFT executable. |
| `--reference` | `str` | `"fast"` | Reference alignment for MAFFT: `"full"` uses the complete packaged alignment; `"fast"` uses the packaged full alignment deduplicated by clustering at 0.8 identity; or provide a path to a `.fasta`/`.fasta.gz` alignment with the same columns. |
| `--model` | `str` | `"oanoufa/sbtr_ntv3"` | Hugging Face sbtr model repo ID or path to a local model directory. |
| `--backbone` | `str` | `None` | Local directory containing the backbone configuration and code. Overrides the Hub backbone in the model config; use with `--model` for offline runs. |
| `--revision` | `str` | `v<installed version>` | HuggingFace revision (SHA or tag) of sbtr model (--model); ignored for a local directory. |
| `--gpu` | `flag` | `False` | Enable CUDA GPU acceleration when CUDA is available. The program will fall back to CPU if no GPU is available. |
| `--num-cpu`, `--num_cpu` | `int` | `1` | Number of CPUs for concurrent processing. Must be positive. |
| `--batch-size`, `--batch_size` | `int` | `1` | Model forward-pass batch size. Must be positive. |
| `--no-decoder`, `--no_decoder` | `flag` | `False` | Stop after model inference and skip CRF decoding. Writes predictions, `is_real` masks, and sequence names; results CSV is not produced. |
| `--verbose` | `flag` | `False` | Print detailed model architecture, device, and temporary memmap information. |
| `--wto` | `str` | `""` | Concatenated optional-output flags: `f`, `l`, `r`, `g`, `p`, `m`, `t`, `a`, and/or `c` (see below). |
| `--version` | `flag` | — | Print the sbtr version and default model revision, then exit. |

### Output flag (`--wto`)
With CRF decoding enabled, the tool always outputs `results_<tag>.csv`. You can request additional outputs by concatenating any combination of these letters to `--wto`:

* `r`: Output a region csv containing `(start, end, subtype)` breakpoints.
* `g`: Print the global summary and save it as `summary_<tag>.json`.
* `f`: Generate a detailed png figure per sequence showing the prediction array and the 1D prediction *(adds runtime)*.
* `l`: Generate a lightweight svg figure for each sequence showing only the 1D prediction. If both `l` and `f` are given, both figure formats are produced.
* `p`: Export raw prediction scores as a NumPy (`.npy`) file.
* `m`: Save the model attention masks as a NumPy (`.npy`) file.
* `t`: Print and save `performance_<tag>.txt` with the total runtime, sequence count, runtime per sequence, alignment/forward-pass/decoder timings, peak process memory, and CUDA memory usage when running on a GPU. Steps skipped by `--no-decoder` are reported as not run.
* `a`: Save the MAFFT alignment fed to the model as a FASTA file (the HXB2 reference is included as the first record).
* `c`: Save the MAFFT compact mapout file (map of the insertions removed relative to the reference alignment) as a text file.

*Example:* `--wto fr` outputs both the prediction figures and the genomic regions csv.


## Outputs

With CRF decoding enabled, the following are written to `--out-dir`:

* `results_<tag>.csv`: One row of global results per input sequence.

  The results csv contains one row per sample in the input sequence file. This row details the global results on the sample:
  * `composition` is a string of the subtypes present in the sequence, separated by `_`.
  * `active_positions` is the range of alignment positions (`first-last`) covered by the sequence once flanking unassigned (`U`) positions are trimmed, or `none` if nothing is left.
  * `dominant_subtype` is the subtype in majority in the sequence.
  * `dominant_fraction` is the proportion of `dominant_subtype` in the sequence.
  * `ref_best_crf` is the closest matching CRF sequence in the reference bank.
  * `ref_best_score` is the matching score of `ref_best_crf`.
  * `ref_top5` is the top 5 of the closest CRFs to the input sequence. They are given with their score as `<crf>:<score>`.
  * `active_site_equivalents` lists (joined by `+`) the other CRFs whose subtype structure is fully compatible with `ref_best_crf` over the `active_positions` of the sequence. It is empty when there is none. For partial sequences, these CRFs are added to the candidates of the final decision, since a short fragment cannot discriminate between them.
  * `final_decision` is a summary of all columns and sbtr's global opinion on the sequence. It looks like `<pure/recombinant>.<composition>.<full/partial>[.<assigned/like/unassigned>[.<crf>]]`:
    * *pure* if `dominant_fraction` is at least `0.98` (and the sequence does not contain a `E` or `A5` segment, which are always compared to the CRF bank), *recombinant* otherwise. In the decision string, composition is joined with `+`.
    * *full* if the sequence length is higher or equal than 7000bp, *partial* otherwise.
    * A *full* pure sequence stops there (e.g. `pure.B.full`). Every other sequence is then compared to the CRF bank:
    * *unassigned* if `ref_best_score` is under `0.5` (no CRF is appended).
    * *like* if several CRFs have scores within `0.03` of `ref_best_score` (or, for partial sequences, are active-site equivalents), in which case they are all listed, joined by `+`.
    * *assigned* if `ref_best_crf` sits alone at the top.

The following input-check files are always written to `--out-dir`, including with `--no-decoder`:

* `id_mapping_<tag>.csv`: Sequence IDs that had to be renamed (special characters, duplicates, or clash with a reference ID). Columns: `original_id`, `new_id`.
* `skipped_<tag>.csv`: Sequences that were rejected during input checks (non-nucleotide characters, too long, too few informative positions). Columns: `sequence_name`, `reason`.

Optional outputs, selected with `--wto` are documented above.

With `--no-decoder`, the run stops after the forward pass and writes `predictions_<tag>.npy`, `is_real_<tag>.npy` (positions of the alignment covered by each input sequence), and `names_<tag>.txt` (sequence names, one per line, in the same order as the arrays). No `results_<tag>.csv` is produced. The `--wto t` performance report is still available in this mode.


## Example output

Below is an example run on `35_A1D.AF.2006.051H.GQ477444`, a CRF35_A1D recombinant (subtypes A1 / D). We consider that `--wto` was set to `flgr` to generate both figures and region outputs.

**1. Results csv**

The line corresponding to our example is shown below.

```csv
sample_name,composition,active_positions,dominant_subtype,dominant_fraction,ref_best_crf,ref_best_score,ref_top5,active_site_equivalents,final_decision
35_A1D.AF.2006.051H.GQ477444,A1_D,0-10239,A1,0.9191,35_A1D.AF.05.05AF095.EF158041,0.9875,35_A1D:0.9875  22_01A1:0.8569  45_cpx:0.7816  138_cpx:0.7712  130_A1B:0.7000,,recombinant.A1+D.full.assigned.35_A1D
```

**2. Summary json**

The summary json is printed when `g` is specified in `--wto`. It contains global information on the input batch of sequences. For the sake of the example, the summary JSON presented here is the result of a run on a batch containing our whole CRF test set of 915 sequences.

```
N sequences:              915
Pure / recombinant:       {'recombinant': 0.9027, 'pure': 0.0973}
Full / partial:           {'full': 0.6, 'partial': 0.4}
Top compositions:         {'B_C': 137, 'A1_B_C_E': 129, 'B_F1': 92, 'A1_B_E': 76, 'A1_B_C': 56}
Top dominant subtypes:    {'A1': 322, 'C': 269, 'B': 125, 'F1': 68, 'G': 66}
Top 5 CRF prevalence (assigned):{'01_AE': 0.0061, '02_AG': 0.0061, '03_A6B': 0.0061, '04_cpx': 0.0061, '05_DF': 0.0061}
Recombinant assigned/like/unassigned: {'assigned': 0.5993, 'like': 0.4007}
Low-confidence fraction (<0.5):  0.1497
Top 5 repeated best_ref hits:   {'01_AE.AF.07.569M.GQ477441': 46, '31_BC.BR.02.110PA.EF091932': 18, '06_cpx.AU.96.BFP90.AF064699': 6, '13_cpx.CM.02.02CM_A1394.DQ845388': 6, '89_BF1.BO.99.BOL0137.AY037271': 5}
```

**3. Regions csv**

The region output applies when `r` is specified in `--wto`. It is a single csv file for all the input sequences containing their subtype structure. Here are the entries that would appear for our example sequence. The structure given here is unaligned, meaning it goes from the first position of the input sequence to its last position. It is not aligned to the reference genome HXB2 nor to our reference alignment.

```csv
sample_name,start,end,subtype,length
35_A1D.AF.2006.051H.GQ477444,1,1361,A1,1361
35_A1D.AF.2006.051H.GQ477444,1362,1535,D,174
35_A1D.AF.2006.051H.GQ477444,1536,2101,A1,566
35_A1D.AF.2006.051H.GQ477444,2102,2275,D,174
35_A1D.AF.2006.051H.GQ477444,2276,2387,A1,112
35_A1D.AF.2006.051H.GQ477444,2388,2564,D,177
35_A1D.AF.2006.051H.GQ477444,2565,2624,A1,60
35_A1D.AF.2006.051H.GQ477444,2625,2740,D,116
35_A1D.AF.2006.051H.GQ477444,2741,6724,A1,3984
35_A1D.AF.2006.051H.GQ477444,6725,6779,D,55
35_A1D.AF.2006.051H.GQ477444,6780,8598,A1,1819
```


**4. Figures**

> **Note:** Choosing to output the complete figures (`f` in `--wto`) will increase runtime, especially for large input files. It is not recommended for large batches of sequences (> 100). Lighter figures can be generated with `l` in `--wto`, which only shows the 1D prediction.

One figure for each sequence is output when `f` is specified in `--wto`. It is composed of four panels arranged vertically. The whole figure is set in the all-to-all alignment perspective, so the x-axis is always the genome positions, ranging from 1 to 10240 (length of the alignment).

The top panel shows the loss mask on the sequence, displaying non-N positions. Under it, a panel recalls the positions and frames of genes along HIV-1 genome.

The second panel is the crucial element of the figure. This heatmap shows the model's subtype predictions at each position. As the legend on the right shows, a bright yellow block corresponds to a confident subtype prediction.

The last panel corresponds to the predictions after applying a sliding window. This gives a final 1D list of prediction at single-nucleotide resolution.

<img src="figs/readme/35_A1D.AF.2006.051H.GQ477444_preds.png" width="800">

The lighter figure output (`l` in `--wto`) shows the predictions as a line plot and the last panel, which is the final 1D prediction. It is a compact representation of the subtype structure of the sequence.

<img src="figs/readme/35_A1D.AF.2006.051H.GQ477444_light_preds.svg" width="800">

**Comparison with jpHMM**

As a comparison, we show here the subtype composition of CRF35_A1D across the HIV-1 genome (`gag`, `pol`, `env`, accessory genes) presented in the LANL HIV Database, used here as ground truth. The structure comes from the [original paper that identified this CRF](https://doi.org/10.1089/aid.2006.0299). The Figure was built using LANL Recombinant HIV-1 Drawing Tool.

<img src="figs/readme/35_CRF35_A1D.png" width="800">

This 1D representation compares our results to the output of jpHMM. jpHMM was used with a reference file built using the python script `build_jphmm_ref.py`. It uses the same subtypes (classes) as sbtr. This figure is aligned to our own reference alignment so absolute positions do not give information.

<img src="figs/readme/35_A1D.AF.2006.051H.GQ477444_jphmm_comp.svg" width="800">

We notice that sbtr's sliding-window subtype calls closely track the reference structure and recover breakpoints that jpHMM misses such as the D blocks in the middle of the *pol* gene and the small D block at the center of `env`. sbtr is particularly strong at detecting small blocks, which is a known limitation of HMM-based methods due to their jump penalty. jpHMM also has to output a single subtype at each position, while sbtr can output an *unknown* label when the model is not confident enough.



## Repository breakdown

Using a genomic language model means training a model on sequence data. In the case of HIV-1, sequence data is biased. The distribution of subtypes in sequence data is very different from the distribution of subtypes in actual infections. Also, rare subtypes have very few complete sequences, preventing a deep learning model to accurately recognize those. `data/input` contains all real sequences that were used to train our model. We used LANL HIV-1 2026 full genome reference alignment and HIV-1 2025 full genome Super Filtered Web Alignment. Information on those alignments can be found on [LANL website](https://www.hiv.lanl.gov/content/sequence/NEWALIGN/align.html). The distributions of the sequences from both these alignments per subtype is shown below. We also display the sequence year to evaluate the temporal diversity.

<img src="figs/readme/reference_subtype_distribution_with_year.svg" width="800">

The process used to augment this set to our training set is described precisely in our manuscript. The final distribution after augmentation is shown in the figure below. Our intention here is to keep track of the global prevalence of subtypes, as more common subtypes have greater within-subtype diversity, while still letting the model train on enough sequences of each subtype, even the rarest ones.

<img src="figs/readme/generated_subtype_distribution_with_year.svg" width="800">

The FASTA files in `data/input/diversity` corresponds to all full length genome (>7000nt) sequences in LANL HIV Database for subtypes A, B, C, D, F, G and CRF01_AE. They were used to compute mutation rates per site thanks to [IQ-TREE](https://iqtree.github.io). The average diversity per subtype is shown in the figure below. The diversity is computed as the average number of mutations per site, normalized by the length of the alignment.

<img src="figs/readme/empirical_diversity_avg_smoothed.svg" width="800">

Several distributions characterizing recombinant forms (both real and generated) are shown below. The first figure shows the distribution of the number of breakpoints per recombinant sequence. The second figure shows the distribution of the number of subtypes per sequence. The last figure shows the distribution of the length of recombinant blocks in the sequences.

<img src="figs/readme/crf_dist.svg" width="800">

The recombinant with only one subtype is CRF16_A5U, which is a recombinant of A5 and U (unassigned). We did not count U as a subtype in the distribution of the number of subtypes per sequence.

<img src="figs/readme/synthetic_dist.svg" width="800">

Synthetic data contains many partial sequences, which explains the prevalence of sequences with only one breakpoint.

All scripts in `scripts` were used for preprocessing, data generation, training, building the CRF reference bank and benchmarking.

## LICENSE 

Code in this repository is licensed under CC BY-NC-SA 4.0 (see LICENSE.md). Model weights are licensed under the InstaDeep Open Model Licence v1.0 (see MODEL-LICENSE.md). Both restrict use to non-commercial purposes.
