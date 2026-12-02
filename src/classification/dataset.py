import json
import hashlib
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = PROJECT_ROOT / "data/raw/classification"

APPROVAL_DIR = (
    PROJECT_ROOT
    / "reports/split_v2/approvals"
    / "final_dataset_candidate_v1_approval_20261124"
)

CLASS_NAMES = [
    "glioma_tumor",
    "meningioma_tumor",
    "no_tumor",
    "pituitary_tumor",
]

CLASS_TO_IDX = {
    name: idx for idx, name in enumerate(CLASS_NAMES)
}

SEED = 20261124

EXPECTED_COUNTS = {
    "Train": 1882,
    "Validation": 411,
    "Test": 399,
}


def load_approved_manifest():
    record_path = APPROVAL_DIR / "approval_record.json"
    manifest_path = APPROVAL_DIR / "approved_final_split_manifest.csv"

    record = json.loads(record_path.read_text())

    if record["approval_status"] != "approved_frozen_not_activated":
        raise RuntimeError("Invalid approval status")

    if record["safety"]["approval_explicitly_requested"] is not True:
        raise RuntimeError("Explicit approval required")

    manifest_bytes = manifest_path.read_bytes()

    actual_hash = hashlib.sha256(manifest_bytes).hexdigest()

    if actual_hash != record["approved_manifest"]["sha256"]:
        raise RuntimeError("Manifest SHA256 mismatch")

    if len(manifest_bytes) != record["approved_manifest"]["size_bytes"]:
        raise RuntimeError("Manifest size mismatch")

    df = pd.read_csv(manifest_path)

    if not df["approval_status"].eq(
        record["approval_status"]
    ).all():
        raise RuntimeError("Manifest approval status mismatch")

    df = df[
        df["include_in_approved_manifest"]
        .astype(str).str.strip().str.lower().eq("true")
    ].copy()

    counts = df["approved_assignment_bucket"].value_counts().to_dict()

    if counts != EXPECTED_COUNTS:
        raise RuntimeError(f"Unexpected split counts: {counts}")

    if not df["exact_group_id"].is_unique:
        raise RuntimeError("Duplicate exact group IDs")

    if set(df["class_name"]) != set(CLASS_NAMES):
        raise RuntimeError("Unexpected class labels")

    root = DATA_ROOT.resolve()

    for path in df["canonical_source_path"]:
        resolved = (root / path).resolve()

        if not resolved.is_relative_to(root):
            raise RuntimeError(f"Invalid image path: {path}")

        if not resolved.is_file():
            raise FileNotFoundError(resolved)

    return df


def build_transform(split, image_size=224):
    operations = [
        transforms.Resize((image_size, image_size))
    ]

    if split == "Train":
        operations.extend([
            transforms.RandomRotation(10),
            transforms.ColorJitter(
                brightness=0.1,
                contrast=0.1
            ),
        ])

    operations.extend([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    return transforms.Compose(operations)


class BrainMRIDataset(Dataset):

    def __init__(self, split, manifest, image_size=224):

        if split not in EXPECTED_COUNTS:
            raise ValueError(f"Invalid split: {split}")

        self.split = split

        self.df = manifest[
            manifest["approved_assignment_bucket"] == split
        ].reset_index(drop=True)

        self.transform = build_transform(split, image_size)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_path = DATA_ROOT / row["canonical_source_path"]

        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")

        image = self.transform(image)

        label = CLASS_TO_IDX[row["class_name"]]

        return image, label


def create_dataloader(
    split,
    manifest,
    batch_size=32,
    num_workers=2,
    image_size=224,
):
    dataset = BrainMRIDataset(
        split=split,
        manifest=manifest,
        image_size=image_size,
    )

    generator = torch.Generator().manual_seed(SEED)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "Train"),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=generator,
    )
