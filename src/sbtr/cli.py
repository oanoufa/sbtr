"""Run sbtr to predict HIV-1 subtypes across input sequences."""

import numpy as np
import pandas as pd
import gzip
from Bio import SeqIO
import os
import atexit
import sys
import time
import tempfile
from tqdm import tqdm
from pathlib import Path
import shutil

from sbtr import config
from sbtr.preprocessing_aux import run_mafft_addfragments, load_reference_ids, dealign_to_records, parse_compactmapout, decode_sample, _print_performance_report, check_inputs, _is_hxb2, global_results
from sbtr.decoder_class import CRFReferenceDecoder

ST_TO_ID_DICT       = config.ST_TO_ID_DICT
NUM_SUBTYPES        = len(ST_TO_ID_DICT)
MODEL_CONFIG        = config.MODEL_CONFIG
ATA_LEN             = config.ATA_LEN
MAX_LENGTH          = config.SEQ_LEN_AFTER_PAD
PAD_MULTIPLE_OF     = config.PAD_LEN
PROB_ZERO_THRESHOLD = config.PROB_ZERO_THRESHOLD
TOP_K_REF           = config.TOP_K_REF

import argparse

WTO_FLAGS = frozenset("flrpmtacg")

class DefaultsRawTextHelpFormatter(
    argparse.ArgumentDefaultsHelpFormatter,
    argparse.RawTextHelpFormatter,
):
    pass


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return parsed


def _validate_wto(value: str) -> str:
    unknown = sorted(set(value) - WTO_FLAGS)
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown output flag(s) {''.join(unknown)!r}; choose from {''.join(sorted(WTO_FLAGS))}"
        )
    return value


class _FailedRunCleanup:
    def __init__(self):
        self._paths = set()
        self._succeeded = False
        atexit.register(self.cleanup)

    def track(self, path: Path) -> None:
        path = Path(path)
        if not path.exists():
            self._paths.add(path)

    def mark_success(self) -> None:
        self._succeeded = True

    def cleanup(self) -> None:
        if self._succeeded:
            return
        for path in self._paths:
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                print(f"[warn] Could not remove incomplete output {path}: {exc}", file=sys.stderr)


parser = argparse.ArgumentParser(
    prog="sbtr",
    description=f"""sbtr {config.GH_REVISION} - HIV-1 fine-grain subtyping with genomic language models.

Infers HIV-1 subtype per position by aligning query sequences to the HIV-1 reference,
running the language model, and comparing predictions against CRF reference sequences.

Always writes results_<tag>.csv to the output directory.""",
    epilog="""Authors: Olivier Anoufa, Anna Zhukova, Luc Blassel
Affiliation: Institut Pasteur, IBENS, Sorbonne Université, Paris, France.

Examples:
  sbtr --seq sequences.fasta
  sbtr --seq sequences.fasta --out-dir ./output --tag my_run --cpu 4 --gpu --batch-size 16 --wto lrt""",
    formatter_class=DefaultsRawTextHelpFormatter,
)

input_group = parser.add_argument_group("Input and output")
input_group.add_argument(
    "--seq",
    type=str,
    required=True,
    help=(
        "Path to query sequences or an alignment file. Supported formats: FASTA, FASTQ, PHYLIP, NEXUS. Will be dealigned and re-aligned internally."
    ),
)
input_group.add_argument(
    "--mafft-bin", "--mafft_bin",
    dest="mafft_bin",
    type=str,
    default="mafft",
    help="Path to the MAFFT executable.",
)
input_group.add_argument(
    "--reference",
    type=str,
    default="fast",
    help="Reference alignment given to MAFFT: 'full', 'fast' (clustered, shipped with the package) or a path to a .fasta/.fasta.gz with the same columns.",
)
input_group.add_argument(
    "--tag",
    type=str,
    default="my_run",
    help="Text appended to all output file names.",
)
input_group.add_argument(
    "--out-dir", "--out_dir",
    dest="out_dir",
    type=str,
    default="./sbtr_output",
    help="Output directory path.",
)


model_group = parser.add_argument_group("Model")
model_group.add_argument(
    "--model",
    type=str,
    default=os.environ.get("SBTR_MODEL_DIR", MODEL_CONFIG["model_name"]),
    help="If set, uses $SBTR_MODEL_DIR, otherwise using Hugging Face sbtr model ID. Can also be the path to a local model directory.",
)
model_group.add_argument(
    "--backbone",
    type=str,
    default=os.environ.get("SBTR_BACKBONE_DIR"),
    help="If set, uses $SBTR_BACKBONE_DIR. Local directory with the backbone config and code (overrides the Hub backbone named in the model's config.json). Use it for offline runs without a token.",
)
model_group.add_argument(
    "--revision",
    type=str,
    default=config.HF_REVISION,
    help="HuggingFace revision (SHA or tag) of sbtr model (--model); ignored for a local directory.",
)

runtime_group = parser.add_argument_group("Runtime")
runtime_group.add_argument(
    "--gpu", action="store_true", help="Enable CUDA GPU acceleration if available."
)
runtime_group.add_argument(
    "--num-cpu", "--num_cpu",
    dest="num_cpu",
    type=_positive_int,
    default=1,
    help="Number of CPUs for concurrent processing.",
)
runtime_group.add_argument(
    "--batch-size", "--batch_size",
    dest="batch_size",
    type=_positive_int,
    default=1,
    help="Batch size for the model forward pass.",
)
runtime_group.add_argument(
    "--no-decoder", "--no_decoder",
    dest="no_decoder",
    action="store_true",
    help="Stop after the model forward pass and skip CRF decoding.",
)
runtime_group.add_argument(
    "--verbose",
    action="store_true",
    help="Print detailed model, device, and temporary-file information.",
)

output_group = parser.add_argument_group("Optional outputs")
output_group.add_argument(
    "--wto",
    type=_validate_wto,
    default="",
    metavar="FLAGS",
    help="""Concatenated output flags:
  f  Detailed per-sequence PNG figures (increases runtime)
  l  Lightweight per-sequence SVG figures
  r  Regions CSV
  g  Print and save global summary JSON
  p  Raw predictions NumPy file
  m  Attention masks NumPy file
  t  Print and save timing and memory report
  a  Query alignment FASTA
  c  MAFFT compact mapout file""",
)

info_group = parser.add_argument_group("Information")
info_group.add_argument(
    "--version", action="version",
    version=(
        f"%(prog)s {config.VERSION} "
        f"(default model {MODEL_CONFIG['model_name']}@{config.HF_REVISION})"
    ),
)

# Worker function to run in parallel on CPU worker processes
def process_single_sample_worker(
    sample_name: str,
    preds_slice: np.ndarray,
    ploss_slice: np.ndarray,
    compactmapout_entry: list,
    is_real: np.ndarray,
    crf_decoder: CRFReferenceDecoder,
    wto: str,
    hxb2_to_ata: dict,
    sample_vis_dir: Path,
    ) -> tuple[str, list[str]]:
    """Runs CRF decoding on CPU thread/process and prepares data for figure rendering."""

    # 1. CRF Decoder Query
    crf_result = decode_sample(crf_decoder, sample_name, preds_slice, is_real,
                               hxb2_to_ata, compactmapout_entry)

    # 2. String formatting for main CSV
    topx_ref = "  ".join(
        f"{r['crf_type']}:{r['max_score']:.4f}"
        for r in crf_result["top_crf_types"][:TOP_K_REF]
    )
    best_ref_crf = crf_result["top_sequences"][0]["name"]
    best_ref_distance = crf_result["top_crf_types"][0]["max_score"]
    active_site_equivalents = [
        eq["crf_type"]
        for eq in crf_result.get("active_site_equivalents", [])
    ]
    active_site_equivalents_str = '+'.join(active_site_equivalents)

    result_line = (
        f"{sample_name},"
        f"{crf_result['composition_str']},{crf_result['active_positions']},"
        f"{crf_result['dominant_subtype']},{crf_result['dominant_fraction']:.4f},"
        f"{best_ref_crf},{best_ref_distance:.4f},{topx_ref},{active_site_equivalents_str},"
        f"{crf_result['final_decision']}\n"
    )

    # 3. Region output formatting
    region_lines = []
    if 'r' in wto:
        for start, end, subtype in crf_result["regions_dealigned"]:
            region_lines.append(f"{sample_name},{start},{end},{subtype},{end - start + 1}\n")

    if 'l' in wto:
        from sbtr.figs import visualize_combined_light
        out_path = str(sample_vis_dir / f"{sample_name}_light_preds.svg")
        visualize_combined_light(
            regions_aligned=crf_result["regions_aligned"],
            hxb2_to_ata=hxb2_to_ata,
            preds_slice=preds_slice,
            pure_st_to_id_dict=ST_TO_ID_DICT,
            n_total=ATA_LEN,
            path=out_path,
            min_peak=PROB_ZERO_THRESHOLD,
            floor=0.01
        )

    if 'f' in wto:
        from sbtr.figs import visualize_sample_probs
        out_path = str(sample_vis_dir / f"{sample_name}_preds.png")
        visualize_sample_probs(
            preds_slice=preds_slice,
            ploss_slice=ploss_slice,
            sample_name=sample_name,
            regions_aligned=crf_result["regions_aligned"],
            pure_st_to_id_dict=ST_TO_ID_DICT,
            hxb2_to_ata=hxb2_to_ata,
            path=out_path,
        )


    return result_line, region_lines


def main(argv=None):



    args = parser.parse_args(argv)
    run_started = time.perf_counter()

    seq_path      = Path(args.seq)
    mafft_bin     = args.mafft_bin
    tag           = args.tag
    out_dir       = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    failed_run_cleanup = _FailedRunCleanup()
    for output_name in (
        f"id_mapping_{tag}.csv",
        f"skipped_{tag}.csv",
        f"sequences_{tag}.npy",
        f"labels_{tag}.npy",
        f"loss_masks_{tag}.npy",
        f"predictions_{tag}.npy",
        f"attention_masks_{tag}.npy",
        f"post_loss_masks_{tag}.npy",
    ):
        failed_run_cleanup.track(out_dir / output_name)
    if "c" in args.wto:
        failed_run_cleanup.track(out_dir / f"mapout_{tag}.txt")
    if "a" in args.wto:
        failed_run_cleanup.track(out_dir / f"alignment_{tag}.fasta")
    if args.no_decoder:
        failed_run_cleanup.track(out_dir / f"is_real_{tag}.npy")
        failed_run_cleanup.track(out_dir / f"names_{tag}.txt")
    else:
        failed_run_cleanup.track(out_dir / f"results_{tag}.csv")
        if "g" in args.wto:
            failed_run_cleanup.track(out_dir / f"summary_{tag}.json")
        if "r" in args.wto:
            failed_run_cleanup.track(out_dir / f"regions_dealigned_{tag}.csv")
    if "t" in args.wto:
        failed_run_cleanup.track(out_dir / f"performance_{tag}.txt")
    num_cpu   = args.num_cpu
    batch_size    = args.batch_size
    wto           = args.wto
    gpu           = args.gpu
    no_decoder    = args.no_decoder
    verbose       = args.verbose
    step_times = {}

    print(f"\nRunning sbtr {config.VERSION} with model {args.model}@{args.revision}", flush=True)
    if 'r' in wto:
        print("r in wto: saving subtype regions in a csv", flush=True)
    if 'g' in wto:
        print("g in wto: saving global summary in a json", flush=True)
    if 'p' in wto:
        print("p in wto: saving prediction array in a npy file", flush=True)
    if 'f' in wto:
        print("f in wto: saving figures in figs folder", flush=True)
    if 'l' in wto:
        print("l in wto: saving light svg figures in figs folder", flush=True)
    if 'm' in wto:
        print("m in wto: saving attention masks in a npy file", flush=True)
    if 'a' in wto:
        print("a in wto: saving alignment in a fasta file", flush=True)
    if 'c' in wto:
        print("c in wto: saving MAFFT compact mapout in a txt file", flush=True)
    if 't' in wto:
        print("t in wto: printing and saving a performance report at the end", flush=True)


    num_workers = min(os.cpu_count(), num_cpu)
    if num_workers != num_cpu:
        print(f"\n[warn] Requested {num_cpu} CPUs but only {os.cpu_count()} available; using {num_workers}.", flush=True)
    elif num_workers == 1:
        print(f"\nUsing {num_workers} CPU", flush=True)
    else:
        print(f"\nUsing {num_workers} CPUs", flush=True)

    # Lazy imports
    import torch
    from torch.utils.data import DataLoader
    torch.manual_seed(MODEL_CONFIG["seed"])
    from transformers import AutoTokenizer
    import concurrent.futures
    from concurrent.futures import ThreadPoolExecutor

    from sbtr.dataset_class import HIVSequenceDataset
    from sbtr.model_class import HFModelForHIVSubtyping

    device = "cuda" if torch.cuda.is_available() and gpu else "cpu"
    if gpu and not torch.cuda.is_available():
        print("[warn] --gpu requested but no CUDA device available; using CPU", flush=True)
    elif not gpu and torch.cuda.is_available():
        print("[warn] CUDA device available but --gpu not requested; using CPU", flush=True)
    else:
        print(f"Using torch device {'GPU' if device == 'cuda' else 'CPU'} for inference", flush=True)
    if verbose and torch.cuda.is_available():
        print(f"CUDA device count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  cuda:{i} → {torch.cuda.get_device_name(i)}")
    device = torch.device(device) if isinstance(device, str) else device

    n_packed = int(np.ceil(NUM_SUBTYPES / 8))
    torch.set_float32_matmul_precision('high')

    # Per-run private copy of the reference (honours TMPDIR; removed at exit, even on sys.exit)
    ref_tmp = tempfile.TemporaryDirectory(prefix=f"sbtr_ref_{tag}_", ignore_cleanup_errors=True)
    atexit.register(ref_tmp.cleanup)
    COMBINED_REF_PATH = Path(ref_tmp.name) / "HIV1_COMBINED_REF.fasta"
    ref = args.reference
    REF_GZ_PATH = Path(config.REF_GZ_PATH) if ref == "full" else \
                  Path(config.REF_SMALL_GZ_PATH) if ref == "fast" else Path(ref)
    opener = gzip.open if REF_GZ_PATH.suffix == ".gz" else open
    with opener(REF_GZ_PATH, "rb") as f_in, open(COMBINED_REF_PATH, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)

    # Load combined reference (HXB2 coords + mafft target + ID filter)
    if verbose:
        print(f"\nUsing {ref} reference alignment for MAFFT: {REF_GZ_PATH}", flush=True)
    hxb2_ata_seq = None
    for i, rec in enumerate(SeqIO.parse(str(COMBINED_REF_PATH), "fasta")):
        if i == 0:
            hxb2_ata_seq = str(rec.seq).upper()
            if verbose:
                print(f"  HXB2 record id : {rec.id}")
            break
    if hxb2_ata_seq is None:
        sys.exit("ERROR: combined reference FASTA is empty.")

    ATA_TO_HXB2, HXB2_TO_ATA = config.build_hxb2_ata_maps(hxb2_ata_seq)
    if verbose:
        print(f"  ATA length, HXB2 length     : {ATA_LEN, int(max(ATA_TO_HXB2))}", flush=True)

    reference_ids = load_reference_ids(COMBINED_REF_PATH)

    # Dealign input, align to reference with MAFFT, drop reference seqs
    if verbose:
        print(f"\nDealigning input sequences from: {seq_path}", flush=True)
    else:
        print("\nDealigning input sequences...", flush=True)
    query_records = dealign_to_records(seq_path)
    if len(query_records) == 0:
        sys.exit("ERROR: no query sequences found after dealigning input.")
    query_records = check_inputs(
        query_records, reference_ids,
        id_mapping_path=out_dir / f"id_mapping_{tag}.csv",
        skipped_path=out_dir / f"skipped_{tag}.csv",
    )

    with tempfile.TemporaryDirectory(prefix=f"sbtr_{tag}_", ignore_cleanup_errors=True) as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)

        print(f"Aligning input sequences to {ref} reference using MAFFT ({num_workers} threads)...", flush=True)
        alignment_started = time.perf_counter()
        aligned_fasta, map_file = run_mafft_addfragments(
            query_records=query_records,
            reference_path=COMBINED_REF_PATH,
            mafft_bin=mafft_bin,
            threads=num_workers,
            tmp_dir=tmp_dir,
            verbose=verbose,
        )
        step_times["Alignment (MAFFT)"] = time.perf_counter() - alignment_started

        mafft_mapping = parse_compactmapout(map_file)

        # Queries go to the model; HXB2 is kept only for the saved alignment
        hxb2_rec_ali = None
        records_ali = []
        for rec in SeqIO.parse(str(aligned_fasta), "fasta"):
            if rec.id in reference_ids:
                if hxb2_rec_ali is None and _is_hxb2(rec.id):
                    hxb2_rec_ali = rec
            else:
                records_ali.append(rec)

        if 'c' in wto:
            map_out_path = out_dir / f"mapout_{tag}.txt"
            if map_file is not None and Path(map_file).exists():
                shutil.copy(map_file, map_out_path)
                print(f"MAFFT compact mapout saved: {map_out_path}", flush=True)

    # Clean the potential info added at the beginning of the rec id (r_B+K+A3_2015 became 4ins:5192g-5197a,etc|r_B+K+A3_2015) but stay robust to the eventual presence of other |
    for rec in records_ali:
        rec.id = ''.join(rec.id.split('|')[1:]) if 'ins:' in rec.id else rec.id
    N = len(records_ali)
    if N == 0:
        sys.exit("ERROR: no query sequences remain after removing reference sequences.")

    seq_lens = [len(r.seq) for r in records_ali]
    if len(set(seq_lens)) != 1:
        print("  [warn] Not all sequences have the same length — may not be aligned.",
              flush=True)
    if seq_lens[0] != ATA_LEN:
        sys.exit(
            f"ERROR: query sequences have length {seq_lens[0]} "
            f"but ATA alignment has length {ATA_LEN}."
        )

    seq_names = [rec.id.split()[0] for rec in records_ali]

    if 'a' in wto:
        ali_path = out_dir / f"alignment_{tag}.fasta"
        out_records = list(records_ali)
        if hxb2_rec_ali is not None:
            out_records.insert(0, hxb2_rec_ali)
        for rec in out_records:
            rec.description = ""
        SeqIO.write(out_records, str(ali_path), "fasta")
        print(f"Alignment saved at: {ali_path}", flush=True)
    metadata  = pd.DataFrame({
        "sequence_name": seq_names,
        "split": tag,
    })

    # Allocate memmaps
    out_seqs         = out_dir / f"sequences_{tag}.npy"
    out_lbls         = out_dir / f"labels_{tag}.npy"
    out_masks        = out_dir / f"loss_masks_{tag}.npy"

    seq_mm  = np.lib.format.open_memmap(str(out_seqs),  mode="w+", dtype=np.uint8,
                                         shape=(N, ATA_LEN))
    lbl_mm  = np.lib.format.open_memmap(str(out_lbls),  mode="w+", dtype=np.uint8,
                                         shape=(N, ATA_LEN, n_packed))
    mask_mm = np.lib.format.open_memmap(str(out_masks), mode="w+", dtype=bool,
                                         shape=(N, ATA_LEN))


    if verbose:
        print(f"\nAllocated memmaps:", flush=True)
        print(f"  sequences  : {out_seqs}   shape={seq_mm.shape}", flush=True)
        print(f"  labels     : {out_lbls}  shape={lbl_mm.shape}", flush=True)
        print(f"  loss_masks : {out_masks} shape={mask_mm.shape}", flush=True)

    # Fill memmaps
    zero_lbl_packed = np.zeros((ATA_LEN, n_packed), dtype=np.uint8)
    zero_mask = np.ones(ATA_LEN,             dtype=bool)
    gap_masks = {}

    for i, rec in enumerate(records_ali):
        raw = str(rec.seq).upper()
        
        is_real = np.array([c != '-' for c in raw], dtype=bool)
        gap_masks[rec.id.split()[0]] = is_real

        arr = np.frombuffer(raw.encode(), dtype=np.uint8).copy()
        arr[arr == ord("-")] = ord("N")
        seq_mm[i] = arr
        lbl_mm[i]  = zero_lbl_packed
        mask_mm[i] = zero_mask

    seq_mm.flush()
    lbl_mm.flush()
    mask_mm.flush()
    del records_ali

    model_loading_started = time.perf_counter()
    print("\nLoading model and tokenizer...", flush=True)
    model_used = args.model
    revision = None if Path(model_used).is_dir() else args.revision
    tokenizer = AutoTokenizer.from_pretrained(model_used, trust_remote_code=True, revision=revision)
    extra = {"backbone_name": args.backbone, "backbone_revision": None} if args.backbone else {}
    model = HFModelForHIVSubtyping.from_pretrained(
        model_used, trust_remote_code=True, revision=revision, **extra
    )

    if verbose:
        print(f"\nModel {model_used} with architecture:\n{model}")
        print(f"\nBackbone: {sum(p.numel() for p in model.backbone.parameters()):,} params")
        print(f"Head:     {sum(p.numel() for p in model.subtype_head.parameters()):,} params")

    model = model.to(device)
    model.eval()

    if verbose:
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    # Dataset + loader
    inference_dataset = HIVSequenceDataset(
        seq_mm=seq_mm, lbl_mm=lbl_mm, mask_mm=mask_mm, metadata=metadata,
        tokenizer=tokenizer, n_subtypes=NUM_SUBTYPES,
        max_length=MAX_LENGTH, pad_multiple_of=PAD_MULTIPLE_OF, hxb2_to_ata=HXB2_TO_ATA,
        split=tag,
    )
    inference_loader = DataLoader(
        inference_dataset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda")
    )

    out_preds_path = out_dir / f"predictions_{tag}.npy"
    pred_mm = np.lib.format.open_memmap(
        str(out_preds_path), mode="w+", dtype=np.float32,
        shape=(N, MAX_LENGTH, NUM_SUBTYPES))
    if verbose:
        print(f"Prediction memmap: {out_preds_path}  shape={pred_mm.shape}", flush=True)

    out_att_path = out_dir / f"attention_masks_{tag}.npy"
    att_mm = np.lib.format.open_memmap(
        str(out_att_path), mode="w+", dtype=bool,
        shape=(N, MAX_LENGTH))
    if verbose:
        print(f"Attention masks memmap: {out_att_path} shape={att_mm.shape}", flush=True)

    out_post_loss_path = out_dir / f"post_loss_masks_{tag}.npy"
    ploss_mm = np.lib.format.open_memmap(
        str(out_post_loss_path), mode="w+", dtype=bool,
        shape=(N, MAX_LENGTH))
    if verbose:
        print(f"Loss masks after dataset memmap: {out_post_loss_path} shape={ploss_mm.shape}\n", flush=True)

    inference_rows = (
        metadata[metadata["split"] == tag]
        .reset_index(drop=True)
    )


    crf_decoder = None if no_decoder else CRFReferenceDecoder(
        bank_path=config.BANK_PATH,
        verbose=verbose,
    )
    step_times["Model loading"] = time.perf_counter() - model_loading_started
    # Model forward pass
    print(f"\nRunning model inference on {device} with batch size {batch_size}...", flush=True)

    # if using gpu, ignore the warning about dtype mismatch between input and weight (fused implementation not available for float16)
    if device.type == "cuda":
        import warnings
        warnings.filterwarnings(
            "ignore",
            message=r"Mismatch dtype between input and weight: input dtype = .*Cannot dispatch to fused implementation",
            category=UserWarning,
            module=r"torch\.nn\.functional",
        )

    global_idx = 0
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    forward_started = time.perf_counter()
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=use_cuda): # Mixed precision on GPU only
        for batch in tqdm(inference_loader, desc="Forward pass...", mininterval=30):
            B = batch["input_ids"].shape[0]

            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)

            logits = model(tokens=input_ids, attention_mask=attention_mask)["subtype_logits"]
            pred_probs = torch.sigmoid(logits).cpu().numpy().astype(np.float32) # (B, MAX_LENGTH, NUM_SUBTYPES)
            
            # Write directly to your memmap in batch slices (fast disk writes)
            pred_mm[global_idx : global_idx + B] = pred_probs
            att_mm[global_idx : global_idx + B] = batch["attention_mask"].cpu().numpy()
            ploss_mm[global_idx : global_idx + B] = batch["loss_mask"].cpu().numpy()

            global_idx += B

    if use_cuda:
        torch.cuda.synchronize(device)
    step_times["Forward pass"] = time.perf_counter() - forward_started
    pred_mm.flush()
    att_mm.flush()
    ploss_mm.flush()
    del inference_loader

    if no_decoder:
        np.save(out_dir / f"is_real_{tag}.npy", np.stack([gap_masks[n] for n in seq_names]))
        with open(out_dir / f"names_{tag}.txt", "w") as f:
            f.write("\n".join(seq_names) + "\n")
        for p in (out_seqs, out_lbls, out_masks, out_att_path, out_post_loss_path):
            os.remove(p)
        print(f"--no_decoder: predictions saved in {out_preds_path}", flush=True)
        if 't' in wto:
            _print_performance_report(
                step_times,
                device,
                time.perf_counter() - run_started,
                N,
                out_dir / f"performance_{tag}.txt",
            )
        failed_run_cleanup.mark_success()
        return

    # CRF decoding and figures
    print(f"\nRunning CRF decoding across available CPUs...", flush=True)
    sample_vis_dir = out_dir / "figs"
    if 'f' in wto or 'l' in wto:
        sample_vis_dir.mkdir(parents=True, exist_ok=True)
        for sample_name in seq_names:
            if "f" in wto:
                failed_run_cleanup.track(sample_vis_dir / f"{sample_name}_preds.png")
            if "l" in wto:
                failed_run_cleanup.track(sample_vis_dir / f"{sample_name}_light_preds.svg")

    results_buffer, regions_buffer = [], []

    # Prepare task arguments
    def task_generator():
        for idx in range(N):
            sample_name = metadata.iloc[idx]["sequence_name"]
            yield (
                sample_name,
                pred_mm[idx, :ATA_LEN],
                ploss_mm[idx, :ATA_LEN],
                mafft_mapping.get(sample_name, []),
                gap_masks[sample_name],
                crf_decoder,
                wto,
                HXB2_TO_ATA,
                sample_vis_dir,
            )

    # Execute tasks concurrently across multiple CPU processes
    decoder_started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(process_single_sample_worker, *args): args[0] for args in task_generator()}
        
        for future in tqdm(concurrent.futures.as_completed(futures), total=N, desc="Parallel Decoding", mininterval=5):
            res_line, reg_lines = future.result()

            results_buffer.append(res_line)
            regions_buffer.extend(reg_lines)
    step_times["Decoder"] = time.perf_counter() - decoder_started

    def sort_key(x):
        try:
            # Try to extract and convert the prefix to an integer
            val = int(x.split(',')[0].split('_')[0])
            return (0, val)  # Group 0: Numbered items come first, sorted by number
        except ValueError:
            return (1, x)    # Group 1: Unnumbered items go to the end, sorted alphabetically
    def region_sort_key(item):
        idx, x = item
        try:
            parts = x.split(',')
            region_name = parts[0].strip().lower()
            region_val = int(parts[1].strip())
            return (0, region_name, region_val, idx)  # Group 0: Sorted valid entries (with idx as tie-breaker)
        except (IndexError, ValueError):
            return (1, idx, 0)                        # Group 1: Malformed entries kept in their exact original order

    # Enumerate to keep track of original positions, sort, then extract the values back out
    regions_buffer = [x for _, x in sorted(enumerate(regions_buffer), key=region_sort_key)]
    results_buffer = sorted(results_buffer, key=sort_key)

    # Write results out in bulk
    result_csv_path = out_dir / f"results_{tag}.csv"
    with open(result_csv_path, 'w') as f:
        f.write(
            "sample_name,"
            "composition,active_positions,"
            "dominant_subtype,dominant_fraction,"
            f"ref_best_crf,ref_best_score,ref_top_{TOP_K_REF},"
            "active_site_equivalents,"
            "final_decision"
            "\n"
        )
        f.writelines(results_buffer)
    print(f"\nResults CSV saved: {result_csv_path}", flush=True)


    if 'r' in wto:
        regions_dealigned_csv_path = out_dir / f"regions_dealigned_{tag}.csv"
        print(f"Regions CSV saved: {regions_dealigned_csv_path}", flush=True)
        with open(regions_dealigned_csv_path, 'w') as f:
            f.write("sample_name,start,end,subtype,length\n")
            f.writelines(regions_buffer)



    if 'g' in wto:
        df = pd.read_csv(result_csv_path)
        summary_json_path = out_dir / f"summary_{tag}.json"
        global_results(df, summary_json_path)

    # Remove memmaps files
    os.remove(out_seqs)
    os.remove(out_lbls)
    os.remove(out_masks)
    if 'p' in wto:
        print(f"\nPredictions saved: {out_preds_path}", flush=True)
    else:
        os.remove(out_preds_path)

    if 'm' in wto:
        print(f"\nAttention masks saved: {out_att_path}", flush=True)
    else:
        os.remove(out_att_path)

    os.remove(out_post_loss_path)

    if 't' in wto:
        report_path = out_dir / f"performance_{tag}.txt"
        _print_performance_report(
            step_times,
            device,
            time.perf_counter() - run_started,
            N,
            report_path,
        )

    failed_run_cleanup.mark_success()


if __name__ == "__main__":
    main()