"""
Run the CPU-only paired revision experiment with the unmodified tiny decoder preset.
"""

import json
import platform
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from statistics import mean, stdev
from time import perf_counter

import torch
from torch import Tensor
from torch.nn import functional

from qwentorch.model.config import TINY_CONFIG
from qwentorch.model.decoder import TextDecoder
from qwentorch.research.probes import measure
from qwentorch.research.revisions import EXTRA_RECORDS, KEYS, RECORDS, VALUES, PairsType, extend, histories
from qwentorch.research.transport import WEIGHTS, first_layer, project_first_layer, read_transfer, slow_heads, transfer_losses
from qwentorch.runs import RunType, atomic_output, create_run, save_checkpoint


@dataclass(frozen=True)
class StudyType:
    seeds: tuple[int, ...] = (17, 41, 83)
    steps: int = 600
    batch_pairs: int = 16
    test_batches: int = 32
    learning_rate: float = 0.003
    auxiliary_weight: float = 0.5


@dataclass(frozen=True)
class ResultType:
    seed: int
    arm: str
    steps: int
    train_seconds: float
    parameters: int
    parameters_with_grad: int
    heads: list[int]
    curve: list[dict[str, float]]
    short: dict[str, float]
    long: dict[str, float]


def prepare(study: StudyType, seed: int) -> tuple[list[PairsType], list[PairsType], list[PairsType]]:
    train_rng, test_rng, tail_rng = (Random(f"{split}-{seed}") for split in ("train", "test", "tail"))
    train = [histories(train_rng, study.batch_pairs, held_out=False) for _ in range(study.steps)]
    short = [histories(test_rng, study.batch_pairs, held_out=True) for _ in range(study.test_batches)]
    long = [extend(tail_rng, batch) for batch in short]
    return train, short, long


def objective(model: TextDecoder, batch: PairsType, heads: Tensor, arm: str, study: StudyType) -> tuple[Tensor, Tensor]:
    predictions = model(batch.tokens).logits[:, -1]
    nll = functional.cross_entropy(predictions, batch.answers)
    paths = read_transfer(project_first_layer(model, batch.tokens))
    losses = transfer_losses(paths, heads, batch.old, batch.new)
    loss = nll + study.auxiliary_weight * losses.dot(losses.new_tensor(WEIGHTS[arm]))
    return loss, torch.cat((nll.detach().view(1), losses.detach()))


def train_arm(model: TextDecoder, train: Sequence[PairsType], heads: Tensor, arm: str, study: StudyType) -> list[dict[str, float]]:
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=study.learning_rate)
    curve = []
    window = []
    for step, batch in enumerate(train, 1):
        optimizer.zero_grad(set_to_none=True)
        loss, components = objective(model, batch, heads, arm, study)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite {arm} loss at step {step}.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
        window.append(components)
        if step % 100 == 0 or step == len(train):
            averages = torch.stack(window).mean(0).tolist()
            names = ("nll", "decay", "address", "absolute", "difference")
            curve.append({"step": step, **dict(zip(names, averages, strict=True))})
            print(f"  {arm} {step}/{len(train)}   mean answer NLL {averages[0]:.3f}", flush=True)
            window.clear()
    return curve


def evaluate(model: TextDecoder, batches: Sequence[PairsType], heads: Tensor, path: Path) -> dict[str, float]:
    model.eval()
    chunks = [measure(model, batch, heads) for batch in batches]
    metrics = {name: torch.cat([chunk[name] for chunk in chunks]) for name in chunks[0]}
    if not all(torch.isfinite(values).all() for values in metrics.values()):
        raise FloatingPointError(f"Non-finite measurement for {path.name}.")
    with atomic_output(path) as temporary:
        torch.save(metrics, temporary)
    return {name: values.mean().item() for name, values in metrics.items()}


def summary(results: Sequence[ResultType]) -> str:
    lines = [
        "# Does training the change in memory improve revisions?",
        "",
        "Joint accuracy requires both answers correct. The primary comparison is edit minus absolute on long histories.",
        "",
        "| Seed | Arm | Short joint | Long joint | Late decoy | Keep | Revise | NLL | Train s |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results:
        scores = row.long
        lines.append(
            f"| {row.seed} | {row.arm} | {row.short['joint']:.1%} | {scores['joint']:.1%} | {scores['decoy_joint']:.1%} | {scores['keep']:.1%} | {scores['revise']:.1%} | "
            f"{scores['nll']:.3f} | {row.train_seconds:.1f} |"
        )
    lines.extend(
        [
            "",
            "Late decoy repeats the long joint test with an extra irrelevant mention. Keep, revise and answer NLL use the original long inputs.",
            "",
            "## Paired differences in long joint accuracy",
            "",
        ]
    )
    scores_by_arm = {(r.seed, r.arm): r.long for r in results}
    seeds = [r.seed for r in results if r.arm == "edit"]
    for control in ("absolute", "address", "baseline"):
        gaps = [100 * (scores_by_arm[seed, "edit"]["joint"] - scores_by_arm[seed, control]["joint"]) for seed in seeds]
        values = ", ".join(f"{gap:+.1f}" for gap in gaps)
        spread = f", SD {stdev(gaps):.1f}" if len(seeds) > 1 else ""
        lines.append(f"- Edit minus {control} in percentage points by seed ({values}), mean {mean(gaps):+.1f}{spread}.")

    def intervention_gap(seed: int, arm: str) -> float:
        scores = scores_by_arm[seed, arm]
        return scores["sham_joint"] - scores["restore_joint"]

    shrinkage = mean(intervention_gap(seed, "edit") - intervention_gap(seed, "absolute") for seed in seeds)
    lines.extend(
        [
            "",
            "## Does the decoder use selective erasure?",
            "",
            "Live and stale are mean absolute old-write coefficients in the keep and revise branches of long pairs. Fresh measures the new write. "
            "Restoring the old write should reduce joint accuracy and the new versus old logit margin more than the sham perturbation.",
            "",
            f"Mean reduction in the edit minus absolute gap under restoration relative to sham was {100 * shrinkage:+.1f} percentage points.",
            "",
            "| Seed | Arm | Live | Stale | Fresh | Restored joint | Sham joint | Restore margin drop | Sham margin drop |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in results:
        scores = row.long
        lines.append(
            f"| {row.seed} | {row.arm} | {scores['live']:.4f} | {scores['stale']:.4f} | {scores['fresh']:.4f} | "
            f"{scores['restore_joint']:.1%} | {scores['sham_joint']:.1%} | {scores['restore_drop']:.3f} | {scores['sham_drop']:.3f} |"
        )
    lines.extend(
        [
            "",
            "Seeds are the replicate units. With few seeds, treat this as a screen. Check the per-seed directions, absolute performance "
            "and intervention against the criteria in RESEARCH.md before attributing a difference to erasure.",
        ]
    )
    return "\n".join(lines) + "\n"


def run(study: StudyType = StudyType()) -> RunType:
    run_dir = create_run("revision-transfer")
    print(f"Writing results to {run_dir.results_dir}", flush=True)
    settings = asdict(study) | {
        "config": asdict(TINY_CONFIG.text_config),
        "weights": WEIGHTS,
        "weight_order": ["decay", "address", "absolute", "difference"],
        "keys": KEYS.decode(),
        "values": VALUES.decode(),
        "records": RECORDS,
        "extra_records": EXTRA_RECORDS,
        "train_tokens_per_arm_seed": study.steps * study.batch_pairs * 2 * (3 * RECORDS + 2),
        "answers_per_arm_seed": study.steps * study.batch_pairs * 2,
        "test_pairs_per_length_seed": study.batch_pairs * study.test_batches,
        "optimizer": "AdamW with torch defaults apart from learning rate",
        "clip_norm": 1.0,
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "threads": torch.get_num_threads(),
        "device": "cpu",
        "dtype": str(torch.get_default_dtype()),
    }
    results: list[ResultType] = []

    def publish() -> None:
        report = {"settings": settings, "completed": [asdict(row) for row in results]}
        with atomic_output(run_dir.results_dir / "run.json", replace=True) as temporary:
            temporary.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")

    publish()
    for index, seed in enumerate(study.seeds):
        train, short, long = prepare(study, seed)
        with atomic_output(run_dir.results_dir / f"{seed}-inputs.pt") as temporary:
            torch.save({name: [asdict(batch) for batch in batches] for name, batches in (("train", train), ("short", short), ("long", long))}, temporary)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            initial = TextDecoder(TINY_CONFIG.text_config)
        heads = slow_heads(first_layer(initial))
        # Rotate execution order to vary exposure to warm-up and thermal effects.
        arms = list(WEIGHTS)
        offset = index % len(arms)
        for arm in arms[offset:] + arms[:offset]:
            label = f"{seed}-{arm}"
            print(label, flush=True)
            model = deepcopy(initial)
            start = perf_counter()
            curve = train_arm(model, train, heads, arm, study)
            elapsed = perf_counter() - start
            # Research snapshots must never become the default prompt or posttrain checkpoint.
            save_checkpoint(run_dir.model_dir / f"{label}.pt", model, epoch=1, steps=len(train))
            results.append(
                ResultType(
                    seed=seed,
                    arm=arm,
                    steps=len(train),
                    train_seconds=elapsed,
                    parameters=sum(p.numel() for p in model.parameters()),
                    parameters_with_grad=sum(p.numel() for p in model.parameters() if p.grad is not None),
                    heads=heads.tolist(),
                    curve=curve,
                    short=evaluate(model, short, heads, run_dir.results_dir / f"{label}-short.pt"),
                    long=evaluate(model, long, heads, run_dir.results_dir / f"{label}-long.pt"),
                )
            )
            publish()
    with atomic_output(run_dir.results_dir / "summary.md") as temporary:
        temporary.write_text(summary(results), encoding="utf-8")
    print(run_dir.results_dir / "summary.md")
    return run_dir


if __name__ == "__main__":
    torch.set_num_threads(4)
    run()
