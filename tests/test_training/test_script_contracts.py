"""Synthetic contracts for the retained training entry point; no experiment runs."""

import json

import pytest
import torch


def test_freeze_encoder_prefix_includes_native_embedding_and_preserves_upper_layers():
    from scripts.train import freeze_encoder_layers

    encoder = torch.nn.Module()
    encoder.embedding = torch.nn.Embedding(5, 2)
    encoder.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)])
    encoder.final_norm = torch.nn.LayerNorm(2)
    assert freeze_encoder_layers(encoder, 0) == 0
    assert all(parameter.requires_grad for parameter in encoder.parameters())
    assert freeze_encoder_layers(encoder, 1) == 16
    assert not encoder.embedding.weight.requires_grad
    assert all(not parameter.requires_grad for parameter in encoder.layers[0].parameters())
    assert all(parameter.requires_grad for parameter in encoder.layers[1].parameters())
    assert all(parameter.requires_grad for parameter in encoder.final_norm.parameters())


@pytest.mark.parametrize("count", [-1, 3, True, 1.0])
def test_invalid_freeze_prefix_is_rejected_before_mutation(count):
    from scripts.train import freeze_encoder_layers

    encoder = torch.nn.Module()
    encoder.embedding = torch.nn.Embedding(5, 2)
    encoder.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)])
    with pytest.raises(ValueError, match="encoder layer count"):
        freeze_encoder_layers(encoder, count)
    assert all(parameter.requires_grad for parameter in encoder.parameters())


def test_weights_only_resume_does_not_apply_last_epoch_to_best(tmp_path):
    from scripts.train import resume_start_epoch

    (tmp_path / "last_epoch.json").write_text('{"epoch": 8}')
    assert resume_start_epoch(tmp_path / "last.pt") == 9
    assert resume_start_epoch(tmp_path / "best.pt") == 1
    assert resume_start_epoch(tmp_path / "epoch_3.pt") == 4
    assert resume_start_epoch(tmp_path / "seed_17_best.pt") == 1


def test_training_split_loader_does_not_open_test_data(tmp_path):
    from scripts.train import load_splits

    for name in ("train", "validation", "test"):
        (tmp_path / f"{name}.jsonl").write_text("synthetic fixture")
    calls = []
    result = load_splits(tmp_path, lambda path: calls.append(path) or [])
    assert set(result) == {"train", "val"}
    assert all(not path.endswith("/test.jsonl") for path in calls)


def test_checkpoint_contract_is_available_before_weights_and_cannot_be_replaced(tmp_path):
    import pytest

    from scripts.train import prepare_checkpoint_labels
    from src.utils.labels import BOOK_INPUT_FORMAT, LabelMetadata, load_label_metadata

    metadata = LabelMetadata([], ["genre:fantasy"], "multi_label", BOOK_INPUT_FORMAT, "a" * 64)
    labels = tmp_path / "artifacts" / "labels.json"
    checkpoint_dir = tmp_path / "checkpoints"
    prepare_checkpoint_labels(metadata, labels, checkpoint_dir)
    assert load_label_metadata(labels) == metadata
    assert load_label_metadata(checkpoint_dir / "labels.json") == metadata
    assert not list(checkpoint_dir.glob("*.pt"))
    (checkpoint_dir / "last.pt").write_bytes(b"synthetic weight placeholder")
    prepare_checkpoint_labels(metadata, labels, checkpoint_dir)
    before = labels.read_bytes()
    changed = LabelMetadata([], ["genre:fantasy"], "multi_label", BOOK_INPUT_FORMAT, "b" * 64)
    with pytest.raises(ValueError, match="Different label metadata"):
        prepare_checkpoint_labels(changed, labels, checkpoint_dir)
    assert labels.read_bytes() == before


def test_book_mode_refuses_unbound_existing_checkpoint_directory(tmp_path):
    import pytest

    from scripts.train import prepare_checkpoint_labels
    from src.utils.labels import BOOK_INPUT_FORMAT, LabelMetadata

    (tmp_path / "last.pt").write_bytes(b"legacy weights")
    metadata = LabelMetadata([], ["genre:fantasy"], "multi_label", BOOK_INPUT_FORMAT, "a" * 64)
    with pytest.raises(ValueError, match="fresh directory"):
        prepare_checkpoint_labels(metadata, tmp_path / "other" / "labels.json", tmp_path)
    assert not (tmp_path / "other").exists()


def test_profiler_rejects_empty_active_trace_before_setup(monkeypatch):
    import pytest
    from omegaconf import OmegaConf

    from scripts.profile_training import main

    monkeypatch.setenv("PROFILE_STEPS", "6")
    with pytest.raises(ValueError, match="at least 7"):
        main.__wrapped__(OmegaConf.create({}))


def run_training(monkeypatch, folder, losses, *overrides):
    """Run the real entry point around a fake Trainer that reports these validation losses."""
    from hydra import compose, initialize_config_dir

    from scripts import train

    class FakeTrainer:
        def __init__(self, model, config, **_):
            self.model, self.max_epochs = model, config.max_epochs

        def fit(self, *_, checkpoint_callback, start_epoch):
            history = {}
            for epoch, loss in zip(range(start_epoch, self.max_epochs + 1), losses, strict=True):
                self.model.weight.data.fill_(epoch)
                history[f"val_epoch_{epoch}"] = {"total_loss": loss}
                checkpoint_callback(epoch, self.model, history)
            return history

    fakes = {
        "prepare_training_runtime": lambda cfg: (torch.device("cpu"), None),
        "load_training_datasets": lambda *_, **__: ({"topic": [0]}, {"topic": [0]}),
        "Tokenizer": lambda config: type("Tokenizer", (), {"vocab_size": 1})(),
        "build_task_dataloaders": lambda *_, **__: {},
        "build_training_model": lambda *_, **__: (torch.nn.Linear(1, 1, bias=False), None),
        "compile_training_model": lambda *_: None,
        "Trainer": FakeTrainer,
    }
    for name, fake in fakes.items():
        monkeypatch.setattr(train, name, fake)
    with initialize_config_dir(str(train.PROJECT_ROOT / "configs"), version_base=None):
        cfg = compose(
            "config",
            [
                "training.trainer.tasks=[topic]",
                f"checkpoint_out={folder}/best.pt",
                f"history_out={folder}/history.json",
                *overrides,
            ],
        )
    train.main.__wrapped__(cfg)


def test_resume_keeps_a_better_best_checkpoint_and_the_earlier_history(tmp_path, monkeypatch):
    best = tmp_path / "best.pt"
    resume = [f"resume_from={tmp_path}/last.pt", f"resume_labels={tmp_path}/labels.json"]
    epochs = "training.trainer.max_epochs={}".format

    run_training(monkeypatch, tmp_path, [0.5, 0.9], epochs(2))
    assert torch.load(best)["weight"].item() == 1

    run_training(monkeypatch, tmp_path, [0.8], epochs(3), *resume)
    assert torch.load(best)["weight"].item() == 1
    assert json.loads((tmp_path / "history.json").read_text()).keys() == {
        "val_epoch_1",
        "val_epoch_2",
        "val_epoch_3",
    }

    run_training(monkeypatch, tmp_path, [0.4], epochs(4), *resume)
    assert torch.load(best)["weight"].item() == 4

    with pytest.raises(ValueError, match="Nothing to train"):
        run_training(monkeypatch, tmp_path, [], epochs(4), *resume)
    (tmp_path / "best_epoch.json").unlink()
    with pytest.raises(ValueError, match="no recorded validation loss"):
        run_training(monkeypatch, tmp_path, [0.8], epochs(5), *resume)


def test_training_refuses_a_checkpoint_name_it_would_ignore(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="must end in best.pt"):
        run_training(monkeypatch, tmp_path, [0.5], f"checkpoint_out={tmp_path}/my_run.pt")


@pytest.mark.parametrize("size", ["small", "base", "large"])
def test_training_and_inference_read_the_same_model_config(size, monkeypatch):
    from hydra import compose, initialize_config_dir

    from scripts.train import PROJECT_ROOT
    from src.models import factory
    from src.training.utils import build_native_model

    built = []
    monkeypatch.setattr(
        factory,
        "build_multitask_model",
        lambda *_, config, **__: built.append(config) or torch.nn.Module(),
    )
    with initialize_config_dir(str(PROJECT_ROOT / "configs"), version_base=None):
        cfg = compose("config", [f"model={size}", "model.gradient_checkpointing=true"])
    build_native_model(cfg, None, num_emotions=1, num_topics=1)
    inference = factory.load_model_config(PROJECT_ROOT / "configs" / "model" / f"{size}.yaml")
    assert built[0].gradient_checkpointing
    assert built[0].use_relative_position_bias and inference.use_relative_position_bias


def test_evaluation_refuses_correct_labels_the_checkpoint_does_not_know(tmp_path):
    from types import SimpleNamespace

    from scripts.evaluate import evaluate_emotion

    data = tmp_path / "test.jsonl"
    data.write_text('{"text": "one", "emotions": ["joy", "grief"]}\n')
    with pytest.raises(ValueError, match="grief"):
        evaluate_emotion(SimpleNamespace(emotion_labels=["joy", "anger"]), data)
