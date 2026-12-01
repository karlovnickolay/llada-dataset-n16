"""Collect iLLaDA subset transition tables in the original LLaDA Kaggle NPZ format."""

import argparse
import json
import math
import os
from pathlib import Path
import random
import time

from filelock import FileLock
import numpy as np
import torch


MODEL = "GSAI-ML/iLLaDA-8B-Base"
MODEL_REVISION = "a1b5b5f8a31a3854a46205ee584178c04b45ec9a"
CORPUS = "Salesforce/wikitext"
CORPUS_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
MASK_TOKEN = "<[MASK]>"
MASK_ID = 5
GEN_PROMPTS_PER_BATCH = 32


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompts", type=int, required=True)
    parser.add_argument("--n", type=int, default=16, help="response length; use 5 or 8 for a smoke run")
    parser.add_argument("--split", choices=["train", "heldout"], default="train")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prefix-len", type=int, default=64)
    parser.add_argument("--gen-per-prompt", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--batch-size", type=int, default=32, help="maximum model rows per forward")
    parser.add_argument("--shard-prompts", type=int, default=1)
    parser.add_argument("--store-pair", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--store-extra", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if not 1 <= args.n <= 16:
        parser.error("--n must be between 1 and 16")
    if min(args.prompts, args.prefix_len, args.batch_size, args.shard_prompts) < 1:
        parser.error("prompts, prefix length, batch size and shard size must be positive")
    if args.gen_per_prompt < 0 or args.seed < 0:
        parser.error("generation count and seed must be nonnegative")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("--temperature must be finite and positive")
    return args


def load_windows(tokenizer, args):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    names = (["train-00000-of-00002", "train-00001-of-00002"] if args.split == "train"
             else ["validation-00000-of-00001", "test-00000-of-00001"])
    lines = []
    for name in names:
        path = hf_hub_download(CORPUS, f"wikitext-103-raw-v1/{name}.parquet",
                               repo_type="dataset", revision=CORPUS_REVISION)
        lines.extend(pq.read_table(path, columns=["text"])["text"].to_pylist())
    return make_windows(lines, tokenizer, args)


def make_windows(lines, tokenizer, args):
    # Match the Kaggle notebook's paragraph filter, shuffle, and window sampling.
    rng = random.Random(args.seed)
    candidates = [i for i, t in enumerate(lines) if len(t) >= 400 and not t.lstrip().startswith("=")]
    rng.shuffle(candidates)
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    length = args.prefix_len + args.n
    windows = []
    for start in range(0, len(candidates), 4096):
        paragraphs = [lines[i] for i in candidates[start:start + 4096]]
        for ids in tokenizer(paragraphs, add_special_tokens=False)["input_ids"]:
            if len(ids) < length:
                continue
            offset = rng.randrange(len(ids) - length + 1)
            end = offset + args.prefix_len
            windows.append((bos + ids[offset:end], ids[end:end + args.n]))
            if len(windows) == args.prompts:
                return windows
    raise ValueError(f"Only {len(windows)} eligible corpus windows for {args.prompts} prompts")


@torch.inference_mode()
def sample_continuations(response_logits, prompts, n, k, temperature, gen, device):
    z = torch.tensor([p + [MASK_ID] * n for p in prompts for _ in range(k)], device=device)
    rows = torch.arange(len(z), device=device)
    order = torch.empty((len(z), n), dtype=torch.long, device=device)
    for t in range(n):
        lg = response_logits(z).double()
        p = lg.softmax(-1)
        q = p if temperature == 1.0 else (lg / temperature).softmax(-1)
        xhat = torch.multinomial(q.flatten(0, 1), 1, generator=gen).reshape(len(z), n)
        conf = p.gather(-1, xhat[..., None]).squeeze(-1)
        i = conf.masked_fill(z[:, -n:] != MASK_ID, -torch.inf).argmax(-1)
        z[rows, z.shape[1] - n + i] = xhat[rows, i]
        order[:, t] = i
    if (z[:, -n:] == MASK_ID).any().item():
        raise RuntimeError("The sampler returned a reserved mask token as part of the answer")
    return z[:, -n:].tolist(), order.tolist()


@torch.inference_mode()
def batch_stats(logits, targets, revealed, temperature, store_extra, store_pair):
    # Use the sampler's FP64 softmax for comparisons. exp(log_softmax) can round a tie differently.
    rows, n, vocab = logits.shape
    logits = logits.double()
    logp = logits.log_softmax(-1)
    p = logits.softmax(-1)
    if temperature == 1.0:
        logq, q = logp, p
    else:
        tempered = logits / temperature
        logq, q = tempered.log_softmax(-1), tempered.softmax(-1)
        del tempered
    scores = p.gather(-1, targets[..., None]).squeeze(-1)
    stats = {"logq": logq.gather(-1, targets[..., None]).squeeze(-1)}
    if temperature != 1.0:
        stats["logp"] = logp.gather(-1, targets[..., None]).squeeze(-1)
    if store_extra:
        top = p.topk(2, -1).values
        stats.update(top1=top[..., 0], top2=top[..., 1], entropy=-(p * logp).nan_to_num(0.0).sum(-1))

    sorted_p, index = p.sort(-1)
    cdf = q.gather(-1, index).cumsum(-1).reshape(rows * n, vocab)
    sorted_p = sorted_p.reshape(rows * n, vocab)
    del index, p, q, logp, logq, logits
    thresholds = scores[:, None, :].expand(rows, n, n).reshape(rows * n, n).contiguous()

    def below(inclusive):
        count = torch.searchsorted(sorted_p, thresholds, right=inclusive)
        return torch.where(count > 0, cdf.gather(-1, (count - 1).clamp(min=0)), 0.0).reshape(rows, n, n)

    positions = torch.arange(n, device=targets.device)
    rivals = (~revealed)[:, :, None] & (positions[:, None] != positions)
    win = torch.where(positions[:, None] > positions, below(True), below(False)).clamp(0, 1)
    pair = torch.where(rivals, win, 1.0).log()  # [row, rival, candidate]
    stats["logsel"] = pair.sum(1)
    result = {k: v.masked_fill(revealed, torch.nan).float().cpu().numpy() for k, v in stats.items()}
    if store_pair:
        result["logF"] = pair.transpose(1, 2).masked_fill(revealed[..., None], torch.nan).float().cpu().numpy()
    return result


@torch.inference_mode()
def compute_states(response_logits, prompts, prompt_local, responses, args, device, keys):
    n = args.n
    ns = (1 << n) - 1
    shape = (len(responses), ns, n)
    result = {k: np.empty(shape + ((n,) if k == "logF" else ()), np.float32) for k in keys}
    flat = {k: v.reshape((-1,) + v.shape[2:]) for k, v in result.items()}
    prefixes = torch.tensor(prompts, device=device)
    targets = torch.tensor(responses, device=device)
    local = torch.tensor(prompt_local, device=device)
    bits = 1 << torch.arange(n, device=device)
    total = len(responses) * ns
    started = last_log = time.monotonic()
    for start in range(0, total, args.batch_size):
        end = min(start + args.batch_size, total)
        rows = torch.arange(start, end, device=device)
        text = rows // ns
        revealed = ((rows % ns)[:, None] & bits) != 0
        x = targets[text]
        seq = torch.cat((prefixes[local[text]], torch.where(revealed, x, MASK_ID)), dim=1)
        stats = batch_stats(response_logits(seq), x, revealed, args.temperature,
                            args.store_extra, args.store_pair)
        for key, values in stats.items():
            flat[key][start:end] = values
        now = time.monotonic()
        if now - last_log >= 30 or end == total:
            rate = end / max(now - started, 1e-9)
            print(f"  States {end:,}/{total:,} | {rate:.1f} rows/s | ETA {(total-end)/rate/60:.1f} min",
                  flush=True)
            last_log = now
    return result


def exact_logq(logq, logsel):
    # For each destination, visit parents in the original order of ascending subset ID.
    count, ns, n = logq.shape
    states = np.arange(ns + 1)
    depth = np.zeros(ns + 1, dtype=np.int8)
    for i in range(n):
        depth += (states >> i) & 1
    mass = np.full((count, ns + 1), -np.inf)
    mass[:, 0] = 0.0
    for level in range(1, n + 1):
        layer = states[depth == level]
        for i in reversed(range(n)):
            bit = 1 << i
            dest = layer[(layer & bit) != 0]
            parent = dest ^ bit
            edge = logq[:, parent, i].astype(np.float64) + logsel[:, parent, i]
            mass[:, dest] = np.logaddexp(mass[:, dest], mass[:, parent] + edge)
    return mass[:, ns]


def collect_shard(windows, shard, response_logits, args, device, keys):
    offset = shard * args.shard_prompts
    win = windows[offset:offset + args.shard_prompts]
    prompts = [p for p, _ in win]
    responses, source, order, local = [], [], [], []
    gen = torch.Generator(device=device).manual_seed(args.seed * 1_000_003 + shard)
    k = args.gen_per_prompt
    for start in range(0, len(win), GEN_PROMPTS_PER_BATCH):
        end = min(start + GEN_PROMPTS_PER_BATCH, len(win))
        generated, orders = (sample_continuations(response_logits, prompts[start:end], args.n, k,
                                                  args.temperature, gen, device) if k else ([], []))
        for j in range(start, end):
            begin = (j - start) * k
            responses.extend([win[j][1], *generated[begin:begin + k]])
            source.extend([0] + [1] * k)
            order.extend([[-1] * args.n, *orders[begin:begin + k]])
            local.extend([j] * (1 + k))
    stats = compute_states(response_logits, prompts, local, responses, args, device, keys)
    return dict(prompt_ids=np.asarray(prompts, dtype=np.int32),
                prompt_global=np.arange(offset, offset + len(win), dtype=np.int32),
                prompt_local=np.asarray(local, dtype=np.int32),
                n=np.full(len(responses), args.n, dtype=np.int8),
                response_ids=np.asarray(responses, dtype=np.int32),
                source=np.asarray(source, dtype=np.int8),
                sampler_order=np.asarray(order, dtype=np.int8),
                exact_logq=exact_logq(stats["logq"], stats["logsel"]), **stats)


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def collect(args):
    keys = ["logq", "logsel"]
    if args.temperature != 1.0:
        keys.append("logp")
    if args.store_extra:
        keys.extend(["top1", "top2", "entropy"])
    if args.store_pair:
        keys.append("logF")
    meta = dict(model=MODEL, n=args.n, temperature=args.temperature, n_prompts=args.prompts,
                n_gen_per_prompt=args.gen_per_prompt, prefix_len=args.prefix_len, store_extra=args.store_extra,
                shard_prompts=args.shard_prompts, seed=args.seed, keys=keys, split=args.split,
                store_pair=args.store_pair, dtype=args.dtype, num_workers=1, worker_id=0,
                model_revision=MODEL_REVISION, corpus_revision=CORPUS_REVISION,
                mask_token_id=MASK_ID, transition_version=2)
    meta_path = args.out / "meta.json"
    if meta_path.exists():
        if json.loads(meta_path.read_text(encoding="utf-8")) != meta:
            raise SystemExit("Existing meta.json has different settings. Use a new --out directory.")
    elif any(args.out.glob("shard_*.npz")):
        raise SystemExit("Existing shards have no meta.json. Use a new --out directory.")
    else:
        write_json(meta_path, meta)

    paths = [args.out / f"shard_{i:05d}.npz" for i in range(math.ceil(args.prompts / args.shard_prompts))]
    pending = [i for i, path in enumerate(paths) if not path.is_file()]
    done = len(paths) - len(pending)
    status_path = args.out / "status.json"
    write_json(status_path, dict(done=done, total=len(paths), complete=not pending))
    print(f"Shards: {done}/{len(paths)} complete", flush=True)
    if not pending:
        return
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Install the CUDA PyTorch build and check nvidia-smi.")
    if args.dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise SystemExit("This GPU does not support bfloat16. Pass --dtype float16 with a new --out.")
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    device = torch.device("cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(device)} | {args.dtype} | batch size {args.batch_size}", flush=True)
    model_path = snapshot_download(MODEL, revision=MODEL_REVISION, max_workers=2,
                                   allow_patterns=["*.json", "*.py", "*.jinja", "*.safetensors"])
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.get_added_vocab().get(MASK_TOKEN) != MASK_ID:
        raise RuntimeError(f"Expected {MASK_TOKEN} at token ID {MASK_ID} in the iLLaDA tokenizer")
    windows = load_windows(tokenizer, args)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True, use_safetensors=True,
                                      dtype=getattr(torch, args.dtype), device_map={"": 0},
                                      attn_implementation="sdpa").eval()

    @torch.inference_mode()
    def response_logits(sequences):
        logits = [model(batch, logits_to_keep=args.n).logits.float()
                  for batch in sequences.split(args.batch_size)]
        logits = logits[0] if len(logits) == 1 else torch.cat(logits)
        if not torch.isfinite(logits).all().item():
            raise RuntimeError(f"iLLaDA produced non-finite logits in {args.dtype}")
        return logits

    with torch.inference_mode():
        probe = torch.tensor([windows[0][0] + [MASK_ID] * args.n], device=device)
        response_logits(probe)
    for shard in pending:
        print(f"Shard {shard:05d} ({done + 1}/{len(paths)})", flush=True)
        arrays = collect_shard(windows, shard, response_logits, args, device, keys)
        path = paths[shard]
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(tmp, path)
        del arrays
        done += 1
        write_json(status_path, dict(done=done, total=len(paths), complete=done == len(paths)))
        print(f"Saved {path} ({path.stat().st_size / 2**20:.1f} MiB)", flush=True)


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    lock = FileLock(args.out / ".collect.lock")
    try:
        lock.acquire(timeout=0)
    except TimeoutError:
        raise SystemExit(f"Another collector is already using {args.out}") from None
    try:
        collect(args)
    finally:
        lock.release()


if __name__ == "__main__":
    main()
