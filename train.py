"""One epoch of full fine-tuning. All models use the same loop."""
from time import perf_counter

import torch
from tqdm import tqdm

from models import DEVICE, encode_batch

CHECKPOINT_EVERY = 250


def train_model(model, tokenizer, rows, name, batch_size, options, folder, smoke=False):
    optimizer = torch.optim.AdamW(model.parameters(), lr=options["lr"],
                                  weight_decay=options["weight_decay"])
    step_size = options["effective_batch"]
    resume = folder / "resume.pt"
    start = elapsed = 0
    if resume.exists() and not smoke:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if DEVICE.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        start, elapsed = state["next_row"], state["seconds"]
        del state

    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    begin = perf_counter()
    for i in tqdm(range(start, len(rows), step_size), desc=f"{name} train"):
        group = rows[i:i + step_size]
        optimizer.zero_grad(set_to_none=True)

        # Weight by row count so a partial last batch has the correct mean loss.
        for j in range(0, len(group), batch_size):
            part = group[j:j + batch_size]
            inputs = encode_batch(tokenizer, [r["text"] for r in part], name)
            labels = torch.tensor([r["label"] for r in part], device=DEVICE)
            loss = model(**inputs, labels=labels).loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at row {i + j}")
            (loss * (len(part) / len(group))).backward()

        if smoke and i == 0:
            # Check one small tensor in the encoder and one in the task head.
            encoder = next(p for p in model.base_model.parameters() if p.ndim == 1 and p.grad is not None)
            head = list(model.classifier.parameters())[-1]
            before = encoder.detach().clone(), head.detach().clone()
        optimizer.step()
        if smoke and i == 0:
            if torch.equal(before[0], encoder) or torch.equal(before[1], head):
                raise RuntimeError("Smoke check failed: encoder or head did not update")

        if not smoke and (i // step_size + 1) % CHECKPOINT_EVERY == 0:
            state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                         next_row=i + len(group), seconds=elapsed + perf_counter() - begin,
                         rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state() if DEVICE.type == "cuda" else None)
            temp = folder / "resume.tmp"
            torch.save(state, temp)
            temp.replace(resume)
            del state

    peak = None
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
        peak = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    return dict(train_seconds=round(elapsed + perf_counter() - begin, 2), peak_mib=peak)
