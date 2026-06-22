from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

sitk = pytest.importorskip("SimpleITK")
torch = pytest.importorskip("torch")


def _write_image(path: Path, array: np.ndarray, reference: sitk.Image | None = None) -> None:
    image = sitk.GetImageFromArray(array.astype(np.float32))
    if reference is not None:
        image.CopyInformation(reference)
    else:
        image.SetSpacing((1.2, 1.1, 2.0))
        image.SetOrigin((3.0, 4.0, 5.0))
        image.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    sitk.WriteImage(image, str(path))


def _make_case(case_dir: Path, offset: float) -> None:
    case_dir.mkdir(parents=True, exist_ok=True)
    shape = (12, 20, 20)
    rng = np.random.default_rng(int(offset))
    zz, yy, xx = np.indices(shape)
    mask = ((zz - 6) ** 2 / 25 + (yy - 10) ** 2 / 64 + (xx - 10) ** 2 / 64) <= 1
    cbct = rng.normal(loc=-700 + offset, scale=60, size=shape).astype(np.float32)
    ct = cbct + 25.0
    cbct[mask] = rng.normal(loc=120 + offset, scale=30, size=int(mask.sum()))
    ct[mask] = cbct[mask] + 10.0
    reference = sitk.GetImageFromArray(cbct)
    reference.SetSpacing((1.2, 1.1, 2.0))
    reference.SetOrigin((3.0 + offset, 4.0, 5.0))
    reference.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    sitk.WriteImage(reference, str(case_dir / "cbct.mha"))
    _write_image(case_dir / "ct.mha", ct, reference)
    _write_image(case_dir / "mask.mha", mask.astype(np.float32), reference)


def test_imagepasnet_repro_smoke_pipeline(tmp_path: Path) -> None:
    from imagepasnet_repro.batch_inference import run_batch_inference
    from imagepasnet_repro.evaluate import run_evaluate
    from imagepasnet_repro.inference import run_inference
    from imagepasnet_repro.prepare import run_prepare
    from imagepasnet_repro.train import run_training

    data_root = tmp_path / "data"
    _make_case(data_root / "HN" / "case_001", offset=1)
    _make_case(data_root / "HN" / "case_002", offset=2)
    output_dir = tmp_path / "runs" / "imagepasnet_HN"

    split_path, stats_path = run_prepare(
        data_root=data_root,
        output_dir=output_dir,
        region="HN",
        train_ratio=0.5,
        seed=7,
        file_names=("cbct.mha", "ct.mha", "mask.mha"),
        overwrite_split=True,
    )

    stats = json.loads(stats_path.read_text())
    assert stats["stats_scope"] == "mask"
    assert stats["case_count"] == 1
    assert stats["cbct_std"] > 0
    assert stats["ct_std"] > 0

    run_training(
        stage="l1",
        data_root=data_root,
        output_dir=output_dir,
        region="HN",
        max_epochs=1,
        batch_size=1,
        patch_size=(8, 16, 16),
        samples_per_epoch=1,
        validation_interval=1,
        checkpoint_interval=1,
        base_channels=4,
        channel_multipliers=(1, 2),
        blocks_per_stage=1,
        decoder_blocks_per_stage=1,
        num_workers=0,
        amp=False,
        seed=7,
        device="cpu",
        overwrite_split=False,
    )

    checkpoint = output_dir / "checkpoints" / "best_l1.pth"
    assert checkpoint.exists()

    case_dir = data_root / "HN" / "case_002"
    single_pred = tmp_path / "single_pred.mha"
    run_inference(
        checkpoint=checkpoint,
        input_cbct=case_dir / "cbct.mha",
        input_mask=case_dir / "mask.mha",
        stats_json=stats_path,
        output_path=single_pred,
        patch_size=(8, 16, 16),
        step_size=0.5,
        device="cpu",
    )
    assert single_pred.exists()
    pred_image = sitk.ReadImage(str(single_pred))
    cbct_image = sitk.ReadImage(str(case_dir / "cbct.mha"))
    assert pred_image.GetSize() == cbct_image.GetSize()
    assert pred_image.GetSpacing() == cbct_image.GetSpacing()
    assert pred_image.GetOrigin() == cbct_image.GetOrigin()
    assert pred_image.GetDirection() == cbct_image.GetDirection()

    batch_dir = output_dir / "val_predictions"
    run_batch_inference(
        checkpoint=checkpoint,
        data_root=data_root,
        split_json=split_path,
        stats_json=stats_path,
        output_dir=batch_dir,
        split="val",
        patch_size=(8, 16, 16),
        step_size=0.5,
        device="cpu",
    )
    assert list(batch_dir.glob("*.mha"))

    output_csv = output_dir / "metrics" / "per_case_metrics.csv"
    output_json = output_dir / "metrics" / "summary_metrics.json"
    run_evaluate(
        pred_dir=batch_dir,
        data_root=data_root,
        split_json=split_path,
        split="val",
        output_csv=output_csv,
        output_json=output_json,
    )
    assert output_csv.exists()
    summary = json.loads(output_json.read_text())
    assert summary["case_count"] == 1
    assert summary["mae_masked_hu_mean"] >= 0


def test_patch_dataset_epoch_changes_sample_sequence(tmp_path: Path) -> None:
    from imagepasnet_repro.dataset import PatchDataset
    from imagepasnet_repro.io import discover_cases
    from imagepasnet_repro.prepare import run_prepare

    data_root = tmp_path / "data"
    for index in range(4):
        _make_case(data_root / "HN" / f"case_{index:03d}", offset=float(index + 1))
    output_dir = tmp_path / "runs" / "imagepasnet_HN"
    _, stats_path = run_prepare(
        data_root=data_root,
        output_dir=output_dir,
        region="HN",
        train_ratio=0.75,
        seed=7,
        file_names=("cbct.mha", "ct.mha", "mask.mha"),
        overwrite_split=True,
    )
    stats = json.loads(stats_path.read_text())
    dataset = PatchDataset(
        cases=discover_cases(data_root, region="HN"),
        stats=stats,
        patch_size=(8, 16, 16),
        samples_per_epoch=6,
        seed=7,
        augment=False,
    )

    def sample_signature() -> list[tuple[str, float]]:
        return [
            (str(dataset[i]["case_id"]), float(dataset[i]["cbct"].sum()))
            for i in range(len(dataset))
        ]

    epoch0 = sample_signature()
    dataset.set_epoch(1)
    epoch1 = sample_signature()
    dataset.set_epoch(0)
    epoch0_again = sample_signature()

    assert epoch1 != epoch0
    assert epoch0_again == epoch0


def test_default_training_config_matches_official_no_aug_mean_reconstruction(tmp_path: Path) -> None:
    from imagepasnet_repro.prepare import run_prepare
    from imagepasnet_repro.train import run_training

    data_root = tmp_path / "data"
    _make_case(data_root / "HN" / "case_001", offset=1)
    _make_case(data_root / "HN" / "case_002", offset=2)
    output_dir = tmp_path / "runs" / "imagepasnet_HN"
    run_prepare(
        data_root=data_root,
        output_dir=output_dir,
        region="HN",
        train_ratio=0.5,
        seed=7,
        file_names=("cbct.mha", "ct.mha", "mask.mha"),
        overwrite_split=True,
    )

    run_training(
        stage="l1",
        data_root=data_root,
        output_dir=output_dir,
        region="HN",
        max_epochs=1,
        batch_size=1,
        patch_size=(8, 16, 16),
        samples_per_epoch=1,
        validation_interval=1,
        checkpoint_interval=1,
        base_channels=4,
        channel_multipliers=(1, 2),
        blocks_per_stage=1,
        decoder_blocks_per_stage=1,
        num_workers=0,
        amp=False,
        seed=7,
        device="cpu",
        overwrite_split=False,
    )

    config = json.loads((output_dir / "config.yaml").read_text())
    assert config["training"]["augmentation"] == "none"
    assert config["validation"]["volume_aggregation"] == "mean"
    assert config["model"]["upsample_mode"] == "trilinear"
    assert config["training"]["activation_checkpointing"] is False
    assert config["model"]["features_per_stage"] == [4, 8]
    assert config["model"]["encoder_blocks_per_stage"] == [1, 1]
    assert config["model"]["decoder_blocks_per_stage"] == [1]


def test_nnresunet_matches_official_3d_fullres_plan_defaults() -> None:
    from imagepasnet_repro.models import NNResUNet3D

    model = NNResUNet3D()
    assert model.features_per_stage == (32, 64, 128, 256, 320, 320)
    assert model.kernel_sizes == ((1, 3, 3), (3, 3, 3), (3, 3, 3), (3, 3, 3), (3, 3, 3), (3, 3, 3))
    assert model.strides == ((1, 1, 1), (1, 2, 2), (2, 2, 2), (2, 2, 2), (2, 2, 2), (1, 2, 2))
    assert model.encoder_blocks_per_stage == (1, 3, 4, 6, 6, 6)
    assert model.decoder_blocks_per_stage == (2, 2, 2, 2, 2)
    assert model.conv_bias is True
    assert not any(isinstance(module, torch.nn.ConvTranspose3d) for module in model.modules())
    assert sum(1 for module in model.modules() if isinstance(module, torch.nn.Conv3d)) == 92
    assert sum(parameter.numel() for parameter in model.parameters()) == 122270917

    small = NNResUNet3D(base_channels=2)
    small.eval()
    x = torch.randn(1, 1, 16, 64, 64)
    y = small(x)
    assert y.shape == x.shape


def test_nnresunet_activation_checkpointing_backward() -> None:
    from imagepasnet_repro.models import NNResUNet3D

    model = NNResUNet3D(base_channels=2, activation_checkpointing=True)
    model.train()
    x = torch.randn(1, 1, 16, 64, 64)
    y = model(x)
    loss = y.square().mean()
    loss.backward()
    first_weight = next(model.parameters())
    assert first_weight.grad is not None
    assert torch.isfinite(first_weight.grad).all()
