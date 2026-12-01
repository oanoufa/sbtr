# A novel HIV-1 fine-grain subtyping tool leveraging genomic language models


<img src="figs/readme/sbtr.svg" width="10000">

<!-- <img src="figs/readme/logo_small.png" width="130" align="left"> -->

**sbtr** is a novel genomic language model tool designed for fine-grain HIV-1 subtyping per nucleotide position. By predicting subtypes at high spatial resolution, sbtr detects novel recombinant forms and identifies precise recombination breakpoints rapidly.

## How it works

sbtr processes input sequences through an automated end-to-end pipeline:
1. **Dealign & align**: Input FASTA sequences or existing alignments are dealigned and aligned against an internal HIV-1 reference alignment using MAFFT.
2. **Genomic language model inference**: Aligned sequences pass through a pre-trained genomic language model that uses [Nucleotide Transformer v3](https://huggingface.co/spaces/InstaDeepAI/ntv3) as a backbone. For each position of the alignment, the model outputs an independent probability (sigmoid) for each subtype. The raw output for one sequence is therefore a 2D array of size (alignment_length, num_subtypes). A value close to 1 in cell i, j means a prediction of subtype j at position i.
3. **Decoding to a 1D label sequence**: The decoder turns this 2D array into a single subtype label per position, using a sliding window:
   * probabilities under a confidence threshold (`0.7`) are set to 0, and positions where no subtype passes the threshold are given a virtual *unknown* (`U`) label;
   * a uniform sliding window of 100 positions, centered on each position, smooths each subtype channel (and the `U` channel);
   * the channel with the highest smoothed value wins, which gives a 1D list of labels at single-nucleotide resolution. Positions before the first and after the last position covered by the sequence are set to `U`.

   Contiguous blocks of identical labels give the subtype regions and breakpoints (`regions_dealigned_<tag>.csv`), and the dominant subtype and composition of the sequence.
4. **CRF comparison & classification**: The 1D label list is compared to a bank of reference 1D label lists, built by running the same model and decoder on 3 sequences of each Circulating Recombinant Form (CRF). For each reference, the matching score is the fraction of positions with the same label, among the positions that are informative in both the query and the reference (references covering too little of the query are discarded). Scores are aggregated per CRF type (best reference of each type), and sbtr finally generates a global subtype assignment (`final_decision`, see below), combining the purity of the sequence, its length, and the best CRF match. An example is given in the readme.



## Installation & setup

sbtr runs inside isolated container environments (Docker or Apptainer/Singularity) to manage CUDA and MAFFT dependencies.

### 1. Retrieve the container

**Docker:**

```bash
docker pull ghcr.io/oanoufa/sbtr:latest
```

**Apptainer:**

```bash
apptainer pull sbtr.sif docker://ghcr.io/oanoufa/sbtr:latest
```



## Usage

> **Note:** A Hugging Face token must be specified (`HF_TOKEN`) to download model weights from InstaDeepAI/NTv3_650M_pre. This token must come from an account with access to the model repository. This can be done at this address [https://huggingface.co/InstadeepAI/NTv3_650M_pre](https://huggingface.co/InstadeepAI/NTv3_650M_pre).

> **Note:** Using gpu is highly recommended if possible. The backbone model contains 650M parameters, running on a computer with high memory is also recommended.

### Running with Docker

```bash
docker run --rm --shm-size=2g \
  -e HF_TOKEN=hf_xxxxxx \
  -v /path/to/data/input:/data/in \
  -v /path/to/data/output:/data/out \
  sbtr \
  --seq /data/in/sequences.fasta \
  --mafft_bin mafft \
  --tag my_sequences \
  --out_dir /data/out \
  --wto r \
  --num_cpu ${N_WORKERS} \
  --gpu \
  --batch_size 8
```


### Running with Apptainer

```bash
apptainer run --nv \
  --env HF_TOKEN=hf_xxxxxx \
  --bind /path/to/tmp:/tmp \
  --bind /path/to/data/input:/data/in \
  --bind /path/to/data/output:/data/out \
  /pasteur/helix/projects/mPath/oanoufa/sbtr/sbtr.sif \
  --seq /data/in/sequences.fasta \
  --mafft_bin mafft \
  --tag my_sequences \
  --out_dir /data/out \
  --wto r \
  --num_cpu ${N_WORKERS} \
  --gpu \
  --batch_size 8
```


## Command line arguments

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--seq` | `str` | *Required* | Path to input FASTA file or alignment of sequences. |
| `--out_dir` | `str` | `"./sbtr_output"` | Output directory destination. |
| `--tag` | `str` | `"sbtr"` | Text appended to generated output file names. |
| `--mafft_bin` | `str` | `"mafft"` | Path to MAFFT executable (assumed on `PATH`). |
| `--gpu` | `flag` | `False` | Enable CUDA GPU acceleration. |
| `--num_cpu` | `int` | `1` | Number of CPUs for concurrent processing. |
| `--batch_size` | `int` | `1` | Forward pass batch size (increase for GPU runs). |
| `--no_decoder` | `flag` | `False` | Stop after the model forward pass: save raw predictions, `is_real` masks and sequence names, skip CRF decoding (no `results`/`summary`). |
| `--wto` | `str` | `""` | Optional outputs to write (see details below). |

### Output flag (`--wto`)
The tool always outputs `results_<tag>.csv` and `summary_<tag>.json`. You can request additional outputs by concatenating any combination of these letters to `--wto`:

* `r`: Output a region csv containing `(start, end, subtype)` breakpoints.
* `f`: Generate a detailed png figure per sequence showing the prediction array and the 1D prediction *(adds runtime)*.
* `l`: Generate a lightweight svg figure for each sequence showing only the 1D prediction. If both `l` and `f` are given, only the light svg figures are produced.
* `p`: Export raw prediction scores as a NumPy (`.npy`) file.
* `m`: Save the model attention masks as a NumPy (`.npy`) file.
* `t`: Print and save `performance_<tag>.txt` with the total runtime, sequence count, runtime per sequence, alignment/forward-pass/decoder timings, peak process memory, and CUDA memory usage when running on a GPU. Steps skipped by `--no_decoder` are reported as not run.
* `a`: Save the MAFFT alignment fed to the model as a FASTA file (the HXB2 reference is included as the first record).
* `c`: Save the MAFFT compact mapout file (map of the insertions removed relative to the reference alignment) as a txt file.

*Example:* `--wto fr` outputs both the prediction figures and the genomic regions csv.


## Outputs

Always written to `--out_dir`:

* `results_<tag>.csv`: One row of global results per input sequence.

  The results csv contains one row per sample in the input sequence file. This row details the global results on the sample:
  * `composition` is a string of the subtypes present in the sequence, separated by `_`. Here `AE_B_C`.
  * `active_positions` is the range of alignment positions (`first-last`) covered by the sequence once flanking unassigned (`U`) positions are trimmed, or `none` if nothing is left.
  * `dominant_subtype` is the subtype in majority in the sequence. Here `C`.
  * `dominant_fraction` is the proportion of `dominant_subtype` in the sequence. Here `0.6100`.
  * `ref_best_crf` is the closest matching CRF sequence in the reference bank. Here `65_cpx.CN.10.YNFL02.KC870028`.
  * `ref_best_score` is the matching score of `ref_best_crf`. Here `0.9288`.
  * `ref_top5` is the top 5 of the closest CRFs to the input sequence. They are given with their score as `<crf>:<score>`. Here `65_cpx:0.9288  106_cpx:0.6668  85_BC:0.6428  110_BC:0.6297  82_cpx:0.6237`.
  * `active_site_equivalents` lists (joined by `+`) the other CRFs whose subtype structure is fully compatible with `ref_best_crf` over the `active_positions` of the sequence. It is empty when there is none. For partial sequences, these CRFs are added to the candidates of the final decision, since a short fragment cannot discriminate between them.
  * `final_decision` is a summary of all columns and sbtr's global opinion on the sequence. It looks like `<pure/recombinant>.<composition>.<full/partial>[.<assigned/like/unassigned>[.<crf>]]`:
    * *pure* if `dominant_fraction` is at least `0.98` (and the sequence does not contain a `E` or `A5` segment, which are always compared to the CRF bank), *recombinant* otherwise. In the decision string, composition is joined with `+`.
    * *full* if the sequence length is higher or equal than 7000bp, *partial* otherwise.
    * A *full* pure sequence stops there (e.g. `pure.B.full`). Every other sequence is then compared to the CRF bank:
    * *unassigned* if `ref_best_score` is under `0.5` (no CRF is appended).
    * *like* if several CRFs have scores within `0.03` of `ref_best_score` (or, for partial sequences, are active-site equivalents), in which case they are all listed, joined by `+`.
    * *assigned* if `ref_best_crf` sits alone at the top.

* `summary_<tag>.json`: Run metadata and summary statistics on the input batch of sequences.

* `id_mapping_<tag>.csv`: Sequence IDs that had to be renamed (special characters, duplicates, or clash with a reference ID). Columns: `original_id`, `new_id`.
* `skipped_<tag>.csv`: Sequences that were rejected during input checks (non-nucleotide characters, too long, too few informative positions). Columns: `sequence_name`, `reason`.

Optional outputs, selected with `--wto`:

| Flag | File(s) | Content |
| :--- | :--- | :--- |
| `r` | `regions_dealigned_<tag>.csv` | Subtype regions `(sample_name, start, end, subtype, length)` for all sequences, in unaligned coordinates. |
| `f` | `figs/<sample_name>_preds.png` | Detailed figure per sequence (loss mask, genes, prediction heatmap, sliding-window prediction). |
| `l` | `figs/<sample_name>_light_preds.svg` | Lightweight 1D figure per sequence. Takes precedence over `f`. |
| `p` | `predictions_<tag>.npy` | Raw model probabilities, `float32` array of shape `(n_sequences, max_length, n_subtypes)` (first `alignment_length` positions are meaningful). |
| `m` | `attention_masks_<tag>.npy` | Attention masks, boolean array of shape `(n_sequences, max_length)`. |
| `a` | `<input_name>_ali.fasta` | MAFFT alignment of the input sequences against the reference alignment (HXB2 first, reference sequences removed). |
| `c` | `<input_name>_mapout.txt` | MAFFT compact mapout file. |

`<input_name>` is the file name of `--seq` without its extension.

With `--no_decoder`, the run stops after the forward pass and writes `predictions_<tag>.npy`, `is_real_<tag>.npy` (positions of the alignment covered by each input sequence) and `names_<tag>.txt` (sequence names, one per line, same order as the arrays). No `results`/`summary` file is produced.


## Example output

Below is an example run on `65_cpx.CN.11.ANHUI_HF104.KC183778`, a CRF65_cpx recombinant (subtypes 01_AE / B / C). We consider that `--wto` was set to `fr` to generate both figures and region outputs.

The line corresponding to our example is shown below.

```csv
sample_name,composition,active_positions,dominant_subtype,dominant_fraction,ref_best_crf,ref_best_score,ref_top5,active_site_equivalents,final_decision
65_cpx.CN.11.ANHUI_HF104.KC183778,AE_B_C,<first>-<last>,C,0.6100,65_cpx.CN.10.YNFL02.KC870028,0.9288,65_cpx:0.9288  106_cpx:0.6668  85_BC:0.6428  110_BC:0.6297  82_cpx:0.6237,,recombinant.AE+B+C.full.assigned.65_cpx
```

**2. Summary json**

The summary json contains global information on the input batch of sequences. For the sake of the example, the summary JSON presented here is the result of a run on a batch containing both the example and three other CRF sequences.

```json
{
  "n_sequences": 4,
  "composition_prevalence": {
    "AE_C_B": 0.5,
    "B_C": 0.25,
    "B_F1": 0.25
  },
  "dominant_subtype_prevalence": {
    "C": 0.75,
    "B": 0.25
  },
  "pure_vs_recombinant": {
    "recombinant": 1.0
  },
  "full_vs_partial": {
    "full": 0.75,
    "partial": 0.25
  },
  "recombinant_assigned_vs_unassigned": {
    "assigned": 1.0
  },
  "crf_prevalence_among_assigned": {
    "65_cpx": 0.5,
    "64_BC": 0.25,
    "70_BF1": 0.25
  },
  "crf_prevalence_among_like_and_assigned": {
    "65_cpx": 0.5,
    "64_BC": 0.25,
    "70_BF1": 0.25
  },
  "dominant_fraction_stats": {
    "mean": 0.7046,
    "std": 0.1396,
    "min": 0.5971,
    "50%": 0.6558,
    "max": 0.9098
  },
  "low_confidence_fraction": 0.0,
  "repeated_best_ref": {
    "65_cpx.CN.11.ANHUI_HF104.KC183778": 2
  }
}
```

**3. Regions csv**

The region output applies when `r` is specified in `--wto`. It is a single csv file for all the input sequences containing their subtype structure. Here are the entries that would appear for our example sequence. The structure given here is unaligned, meaning it goes from the first position of the input sequence to its last position. It is not aligned to the reference genome HXB2 nor to our reference alignment.

```csv
sample_name,start,end,subtype,length
65_cpx.CN.11.ANHUI_HF104.KC183778,1,505,AE,505
65_cpx.CN.11.ANHUI_HF104.KC183778,506,514,U,9
65_cpx.CN.11.ANHUI_HF104.KC183778,515,796,B,282
65_cpx.CN.11.ANHUI_HF104.KC183778,797,3062,C,2266
65_cpx.CN.11.ANHUI_HF104.KC183778,3063,3345,B,283
65_cpx.CN.11.ANHUI_HF104.KC183778,3346,4146,C,801
65_cpx.CN.11.ANHUI_HF104.KC183778,4147,4352,AE,206
65_cpx.CN.11.ANHUI_HF104.KC183778,4353,4988,C,636
65_cpx.CN.11.ANHUI_HF104.KC183778,4989,5198,AE,210
65_cpx.CN.11.ANHUI_HF104.KC183778,5199,5394,B,196
65_cpx.CN.11.ANHUI_HF104.KC183778,5395,5777,AE,383
65_cpx.CN.11.ANHUI_HF104.KC183778,5778,6917,C,1140
65_cpx.CN.11.ANHUI_HF104.KC183778,6918,7618,B,701
65_cpx.CN.11.ANHUI_HF104.KC183778,7619,7811,AE,193
65_cpx.CN.11.ANHUI_HF104.KC183778,7812,7888,C,77
65_cpx.CN.11.ANHUI_HF104.KC183778,7889,8184,AE,296
65_cpx.CN.11.ANHUI_HF104.KC183778,8185,8343,B,159
65_cpx.CN.11.ANHUI_HF104.KC183778,8344,8762,C,419
65_cpx.CN.11.ANHUI_HF104.KC183778,8763,8930,3'LTR,168
```


**4. Figure**

> **Note:** Choosing to output figures (`f` in `--wto`) will increase runtime, especially for large input files. It is not recommended for large batches of sequences (> 100). Simpler figures can be generated by removing the *sample_name* and *length* columns from the region CSV and using the Recombinant HIV-1 Drawing Tool available at [LANL HIV DB](https://www.hiv.lanl.gov/content/sequence/DRAW_CRF/recom_mapper.html).
 

One figure for each sequence is output when `f` is specified in `--wto`. It is composed of four panels arranged vertically. The whole figure is set in the all-to-all alignment perspective, so the x-axis is always the genome positions, ranging from 1 to 11561 (length of the alignment).

The top panel shows the loss mask on the sequence, displaying non-N positions. Under it, a panel recalls the positions and frames of genes along HIV-1 genome.

The third panel is the crucial element of the figure. This heatmap shows the model's subtype predictions at each position. As the legend on the right shows, a bright yellow block corresponds to a confident subtype prediction.

The last panel corresponds to the predictions after applying a sliding window. This gives a final 1D list of prediction at single-nucleotide resolution.

<img src="figs/readme/65_cpx.CN.11.ANHUI_HF104.KC183778_preds.png" width="800">

**Comparison with jpHMM**

As a comparison, we show here the known subtype composition of CRF65_cpx across the HIV-1 genome (`gag`, `pol`, `env`, accessory genes), used here as ground truth. The structure comes from the [original paper that identified this CRF](https://doi.org/10.1089/aid.2013.0233). The Figure was built using LANL Recombinant HIV-1 Drawing Tool.

<img src="figs/readme/65_cpx_paper.png" width="800">

This 1D representation compares our results to the output of jpHMM. jpHMM was used with a reference file built using the python script `build_jphmm_ref.py`. It uses the same subtypes as us. This figure is unaligned to the reference genome HXB2 so there is a shift of around 600 - 700 positions (missing 5'LTR) between the ground truth blocks and ours.

<img src="figs/readme/65_cpx.CN.11.ANHUI_HF104.KC183778_jphmm_comp.png" width="800">

We notice that sbtr's sliding-window subtype calls closely track the reference structure and recover breakpoints that jpHMM misses such as the B block in the middle of the *pol* gene and the C block in between the two 01_AE blocks at the end of `env`. However, we also notice that our model found two new blocks: a B at the beginning of the genome, after the 01_AE block and a 01_AE block at the beginning of `vif`.

Those two new blocks were further inspected.




## Repository breakdown

Using a genomic language model means training a model on sequence data. In the case of HIV-1, sequence data is biased. The distribution of subtypes in sequence data is very different from the distribution of subtypes in actual infections. Also, rare subtypes have very few complete sequences, preventing a deep learning model to accurately recognize those. `data/input` contains all real sequences that were used to train our model. We used LANL HIV-1 2026 full genome reference alignment and HIV-1 2025 full genome Super Filtered Web Alignment. Information on those alignments can be found on [LANL website](https://www.hiv.lanl.gov/content/sequence/NEWALIGN/align.html). The distributions of the sequences from both these alignments per subtype is shown below. We also display the sequence year to evaluate the temporal diversity.

<img src="figs/readme/ref_ali_dist.png" width="800">

The process used to augment this set to our training set is described precisely in our manuscript. The final distribution after augmentation is shown in the figure below. Our intention here is to keep track of the global prevalence of subtypes, as more common subtypes have greater within-subtype diversity, while still letting the model train on enough sequences of each subtype, even the rarest ones.

<img src="figs/readme/gen_ali_dist.png" width="800">

The FASTA files in `data/input/diversity` corresponds to all full length genome (>7000nt) sequences in LANL HIV Database for subtypes A, B, C, D, F, G and CRF01_AE. They were used to compute mutation rates per site thanks to [IQ-TREE](https://iqtree.github.io).


All scripts in `scripts` were used for preprocessing, data generation, results comparison, or are called during inference.