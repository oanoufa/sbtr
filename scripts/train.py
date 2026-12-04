"""Train the sbtr model and upload completed checkpoints."""

import torch
import pandas as pd
import os
import sys
import gzip
import random
from Bio import SeqIO
from pathlib import Path
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from tqdm import tqdm
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from sbtr import config
from sbtr.dataset_class import HIVSequenceDataset, open_memmaps
from sbtr.model_class import HFModelForHIVSubtyping, HIVSubtypingConfig
from sbtr.metrics_class import HIVSubtypingMetrics, train_step, validation_step
from sbtr.figs import visualize_confusion_matrix

from huggingface_hub import login
TOKEN_PATH = config.TOKEN_PATH
with open(TOKEN_PATH, 'r') as f:
    token = f.read().strip()
login(token=token)

WORKSPACE_PATH     = config.WORKSPACE_PATH
ST_TO_ID_DICT      = config.ST_TO_ID_DICT
NUM_SUBTYPES       = len(ST_TO_ID_DICT)
MODEL_CONFIG       = config.MODEL_CONFIG
MAX_LENGTH         = config.SEQ_LEN_AFTER_PAD
PAD_MULTIPLE_OF    = config.PAD_LEN
COMBINED_REF_PATH = config.COMBINED_REF_PATH
ATA_LEN            = config.ATA_LEN
SEED               = MODEL_CONFIG["seed"]
if MODEL_CONFIG["load_checkpoint"]:
    SEED = random.randint(0, 100)


torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

os.makedirs(MODEL_CONFIG["data_cache_dir"], exist_ok=True)
os.makedirs(MODEL_CONFIG["checkpoint_dir"], exist_ok=True)
os.makedirs(MODEL_CONFIG["metrics_dir"], exist_ok=True)

if __name__ == "__main__":

    combined_ref_path = Path(COMBINED_REF_PATH)
    if combined_ref_path.suffix != ".gz":
        combined_ref_path = combined_ref_path.with_suffix(combined_ref_path.suffix + ".gz")

    print(f"Loading combined reference from: {combined_ref_path}", flush=True)
    hxb2_ata_seq = None

    with gzip.open(combined_ref_path, "rt") as gz_file:
        for i, rec in enumerate(SeqIO.parse(gz_file, "fasta")):
            if i == 0:
                hxb2_ata_seq = str(rec.seq).upper()
                print(f"  HXB2 record id : {rec.id}")
                break

    if hxb2_ata_seq is None:
        sys.exit("ERROR: combined reference FASTA is empty.")

    ATA_TO_HXB2, HXB2_TO_ATA = config.build_hxb2_ata_maps(hxb2_ata_seq)

    print(f"  ATA length, HXB2 length     : {ATA_LEN, int(max(ATA_TO_HXB2))}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_CONFIG["tokenizer"], trust_remote_code=True)

    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  cuda:{i} → {torch.cuda.get_device_name(i)}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Torch CPU threads: {torch.get_num_threads()}")

    model_param = HIVSubtypingConfig(
        backbone_name = MODEL_CONFIG["backbone"],
        backbone_revision = MODEL_CONFIG["backbone_revision"],
        num_subtypes = NUM_SUBTYPES,
        smooth_kernel = MODEL_CONFIG["smooth_kernel"],
        embed_layer = MODEL_CONFIG["embed_layer"],
    )

    model = HFModelForHIVSubtyping.from_pretrained_backbone(model_param)
    print(f"\nModel architecture:\n{model}")
    print(f"\nBackbone: {sum(p.numel() for p in model.backbone.parameters()):,} params")
    print(f"Head:     {sum(p.numel() for p in model.subtype_head.parameters()):,} params")
    model = model.to(device)
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs with DataParallel")
        model = torch.nn.DataParallel(model)

    model.train()

    print(f"Model loaded: {MODEL_CONFIG['model_name']}")
    print(f"Backbone loaded: {MODEL_CONFIG['backbone']}")
    print(f"Tokenizer loaded: {MODEL_CONFIG['tokenizer']}")
    print(f"Number of subtypes: {NUM_SUBTYPES}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Data loading - open memmaps (no RAM allocation for the full dataset)
    seq_mm, lbl_mm, mask_mm = open_memmaps(MODEL_CONFIG["sequences_path"], MODEL_CONFIG["labels_path"], MODEL_CONFIG["loss_masks_path"])
    metadata = pd.read_csv(MODEL_CONFIG["metadata_path"], sep='\t')

    assert seq_mm.shape[0] == len(metadata), "Mismatch between sequences and metadata row counts"
    print(f"Sequences memmap : {seq_mm.shape}  dtype={seq_mm.dtype}")
    print(f"Labels memmap    : {lbl_mm.shape}  dtype={lbl_mm.dtype}")
    print(f"Loss masks memmap: {mask_mm.shape}  dtype={mask_mm.dtype}")

    # Datasets - each split views its subset of rows via stored indices
    train_dataset = HIVSequenceDataset(
        seq_mm=seq_mm, lbl_mm=lbl_mm, mask_mm=mask_mm, metadata=metadata,
        tokenizer=tokenizer, n_subtypes=NUM_SUBTYPES,
        max_length=MAX_LENGTH, pad_multiple_of=PAD_MULTIPLE_OF, hxb2_to_ata=HXB2_TO_ATA,
        split="train",
    )
    val_dataset = HIVSequenceDataset(
        seq_mm=seq_mm, lbl_mm=lbl_mm, mask_mm=mask_mm, metadata=metadata,
        tokenizer=tokenizer, n_subtypes=NUM_SUBTYPES,
        max_length=MAX_LENGTH, pad_multiple_of=PAD_MULTIPLE_OF, hxb2_to_ata=HXB2_TO_ATA,
        split="val",
    )

    # DataLoaders
    train_loader = DataLoader(
        train_dataset, batch_size=MODEL_CONFIG["batch_size"],
        shuffle=True, num_workers=MODEL_CONFIG["num_workers"], pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=MODEL_CONFIG["batch_size"],
        shuffle=False, num_workers=MODEL_CONFIG["num_workers"],
    )

    print(f"\nTrain samples : {len(train_dataset)}")
    print(f"Val samples   : {len(val_dataset)}")

    # Optimizer & scheduler
    backbone = model.module.backbone if isinstance(model, torch.nn.DataParallel) else model.backbone
    subtype_head = model.module.subtype_head if isinstance(model, torch.nn.DataParallel) else model.subtype_head

    optimizer = AdamW([
        {"params": backbone.parameters(),
        "lr": MODEL_CONFIG["learning_rate"] * MODEL_CONFIG["backbone_learning_rate_multiplier"]},
        {"params": subtype_head.parameters(), "lr": MODEL_CONFIG["learning_rate"]},
    ], weight_decay=MODEL_CONFIG["weight_decay"])


    num_warmup_steps = int(MODEL_CONFIG["warmup_proportion"] * MODEL_CONFIG["num_steps_training"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=MODEL_CONFIG["num_steps_training"],
    )

    id_to_st   = {v: k for k, v in ST_TO_ID_DICT.items()}
    n_token_id = tokenizer.encode("N", add_special_tokens=False)[0]

    train_metrics_dir = os.path.join(MODEL_CONFIG["metrics_dir"], f"train_metrics_v{MODEL_CONFIG['model_version']}.tsv")
    train_metrics = HIVSubtypingMetrics(NUM_SUBTYPES, "train",
        output_path=train_metrics_dir,
        id_to_st=id_to_st, n_token_id=n_token_id)

    val_metrics   = HIVSubtypingMetrics(NUM_SUBTYPES, "val",
        output_path=os.path.join(MODEL_CONFIG["metrics_dir"], f"val_metrics_v{MODEL_CONFIG['model_version']}.tsv"),
        id_to_st=id_to_st, n_token_id=n_token_id)

    # Optional: load from checkpoint to resume training
    if MODEL_CONFIG["load_checkpoint"]:
        checkpoint = torch.load(
            os.path.join(MODEL_CONFIG["checkpoint_dir"], MODEL_CONFIG["checkpoint_name"]),
            map_location=device,
            weights_only=True,
        )
        state_dict = checkpoint["model_state_dict"]
        state_dict = {k: v for k, v in state_dict.items() if "rotary_embedding.cos_cached" not in k and "rotary_embedding.sin_cached" not in k}
        load_result = model.load_state_dict(state_dict) # ,strict=False)
        if load_result.missing_keys or load_result.unexpected_keys:
            print(f"  WARNING - missing keys: {load_result.missing_keys}")
            print(f"  WARNING - unexpected keys: {load_result.unexpected_keys}")

        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        curr_train_df = pd.read_csv(train_metrics_dir, sep='\t')
        last_step = curr_train_df['step'].max()
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=0,
            num_training_steps=last_step + MODEL_CONFIG["num_steps_training"],
            last_epoch=last_step - 1,
        )
        best_val_f1 = checkpoint.get("val_f1", 0.0)
        print(f"Loaded checkpoint and resuming at step {last_step} (best_val_f1={best_val_f1:.4f})", flush=True)
    else:
        last_step = 0

    print(f"\nTraining configuration:")
    print(f"  Batch size              : {MODEL_CONFIG['batch_size']}")
    print(f"  Total training steps    : {MODEL_CONFIG['num_steps_training']}")
    print(f"  Learning rate           : {MODEL_CONFIG['learning_rate']}")
    print(f"  Backbone LR multiplier  : {MODEL_CONFIG['backbone_learning_rate_multiplier']}")
    print(f"  Weight decay            : {MODEL_CONFIG['weight_decay']}")
    print(f"  Warmup steps            : {num_warmup_steps}")
    print(f"  Log every               : {MODEL_CONFIG['log_every_n_steps']} steps")
    print(f"  Validate every          : {MODEL_CONFIG['validate_every_n_steps']} steps")

    # Training loop
    print(f"\nStarting training for {MODEL_CONFIG['num_steps_training']} steps\n")

    train_iter  = iter(train_loader)
    best_val_f1 = 0.0
    model.train()

    for step_idx in tqdm(range(MODEL_CONFIG["num_steps_training"]),
                         desc="Training steps...",
                         mininterval=3600):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        train_step(model, optimizer, scheduler, batch, train_metrics, device=device)

        if (step_idx + 1) % (MODEL_CONFIG["log_every_n_steps"]) == 0:
            train_metrics.print_metrics()
            train_metrics.save_metrics(step=last_step + step_idx + 1)
            train_metrics.reset()

        if (step_idx + 1) % (MODEL_CONFIG["validate_every_n_steps"]) == 0:
            print(f"\nRunning validation at step {last_step + step_idx + 1}...")
            model.eval()

            for i, val_batch in enumerate(val_loader):
                validation_step(model, val_batch, val_metrics, device=device)
                if i + 1 >= MODEL_CONFIG["max_val_batches"]:
                    break

            # If we are at the last validation step, compute and save final metrics (including confusion matrices)
            if (step_idx + 1) >= MODEL_CONFIG["num_steps_training"]:
                val_metrics.print_detailed()
                # print confusion matrix
                save_path = f"{WORKSPACE_PATH}/figs/confusion_matrix.html"
                visualize_confusion_matrix(val_metrics, save_path=save_path)
            else:
                val_metrics.print_metrics()
            val_result = val_metrics.compute()
            val_metrics.save_metrics(step=last_step + step_idx + 1)
            val_metrics.reset()

            torch.save({
                "step": step_idx,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "val_f1": val_result["f1/micro"],
            }, os.path.join(MODEL_CONFIG["checkpoint_dir"], MODEL_CONFIG["checkpoint_name"]))

            print("\n" + "-" * 50 + "\nTraining metrics:")
            model.train()

    print(f"\nTraining completed after {MODEL_CONFIG['num_steps_training']} steps.")


# Save locally
HIVSubtypingConfig.register_for_auto_class()
HFModelForHIVSubtyping.register_for_auto_class("AutoModel")

model_to_save = model.module if isinstance(model, torch.nn.DataParallel) else model
model_to_save.save_pretrained(MODEL_CONFIG["checkpoint_dir"])
tokenizer.save_pretrained(MODEL_CONFIG["checkpoint_dir"])

# push to Hugging Face repository
print(f"\nPushing model to HuggingFace")
tokenizer.push_to_hub("oanoufa/sbtr_ntv3_650M")
model.push_to_hub("oanoufa/sbtr_ntv3_650M")
