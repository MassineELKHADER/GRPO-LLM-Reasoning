import os, json, random
import reasoning_gym

def set_seed(s):
    random.seed(s)

def build_examples(env_name, total_size, seed):
    set_seed(seed)
    return reasoning_gym.create_dataset(env_name, seed=seed, size=total_size)

def _counts(n, train_frac, val_frac, test_frac):
    n_train = int(n * train_frac)
    n_val   = int(n * val_frac)
    n_test  = n - n_train - n_val
    return n_train, n_val, n_test

def _write_jsonl(items, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for x in items:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

def _load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def _key(x):
    # key for overlap checks (based on the prompt text)
    return x.get("question", "").strip().lower()

def shuffle_and_partition(examples, sft_frac, seed):
    rng = random.Random(seed)
    idx = list(range(len(examples)))
    rng.shuffle(idx)
    cut = int(len(idx) * sft_frac)
    sft_idx = idx[:cut]
    rl_idx  = idx[cut:]
    sft_pool = [examples[i] for i in sft_idx]
    rl_pool  = [examples[i] for i in rl_idx]
    return sft_pool, rl_pool

def split_train_val_test(pool, train_frac, val_frac, test_frac, seed):
    rng = random.Random(seed)
    idx = list(range(len(pool)))
    rng.shuffle(idx)
    n = len(idx)
    nt, nv, _ = _counts(n, train_frac, val_frac, test_frac)
    train = [pool[i] for i in idx[:nt]]
    val   = [pool[i] for i in idx[nt:nt+nv]]
    test  = [pool[i] for i in idx[nt+nv:]]
    return train, val, test

def check_no_overlap(parts_dict):
    # parts_dict: name -> list
    seen = {}
    for name, items in parts_dict.items():
        for x in items:
            k = _key(x)
            if not k:
                continue
            if k in seen and seen[k] != name:
                raise RuntimeError(f"Overlap between '{seen[k]}' and '{name}' for prompt: {k[:80]}")
            seen[k] = name

def make_and_save_splits(cfg):
    env_name   = cfg.env.name
    total_size = cfg.env.dataset_size
    seed       = cfg.seed

    sft_frac   = getattr(cfg, "data", None) and getattr(cfg.data, "sft_frac", 0.6) or 0.6
    rl_frac    = getattr(cfg, "data", None) and getattr(cfg.data, "rl_frac", 0.4) or 0.4
    train_frac = getattr(cfg, "data", None) and getattr(cfg.data, "train_frac", 0.8) or 0.8
    val_frac   = getattr(cfg, "data", None) and getattr(cfg.data, "val_frac", 0.1)   or 0.1
    test_frac  = getattr(cfg, "data", None) and getattr(cfg.data, "test_frac", 0.1)  or 0.1
    out_dir    = getattr(cfg, "data", None) and getattr(cfg.data, "split_dir", "splits") or "splits"

    if abs(sft_frac + rl_frac - 1.0) > 1e-6:
        raise ValueError("sft_frac + rl_frac must equal 1.0")

    print(f"Building {total_size} examples from '{env_name}' (seed={seed})...")
    examples = build_examples(env_name, total_size, seed)

    sft_pool, rl_pool = shuffle_and_partition(examples, sft_frac, seed+1)

    sft_train, sft_val, sft_test = split_train_val_test(sft_pool, train_frac, val_frac, test_frac, seed+2)
    rl_train,  rl_val,  rl_test  = split_train_val_test(rl_pool,  train_frac, val_frac, test_frac, seed+3)

    parts = {
        "sft_train": sft_train, "sft_val": sft_val, "sft_test": sft_test,
        "rl_train": rl_train,   "rl_val":  rl_val,  "rl_test":  rl_test,
    }
    check_no_overlap(parts)

    _write_jsonl(sft_train, os.path.join(out_dir, "sft_train.jsonl"))
    _write_jsonl(sft_val,   os.path.join(out_dir, "sft_val.jsonl"))
    _write_jsonl(sft_test,  os.path.join(out_dir, "sft_test.jsonl"))
    _write_jsonl(rl_train,  os.path.join(out_dir, "rl_train.jsonl"))
    _write_jsonl(rl_val,    os.path.join(out_dir, "rl_val.jsonl"))
    _write_jsonl(rl_test,   os.path.join(out_dir, "rl_test.jsonl"))

    print("Saved splits to", out_dir)
    for k, v in parts.items():
        print(f"{k}: {len(v)}")

def load_splits(dir_path):
    return {
        "sft_train": _load_jsonl(os.path.join(dir_path, "sft_train.jsonl")),
        "sft_val":   _load_jsonl(os.path.join(dir_path, "sft_val.jsonl")),
        "sft_test":  _load_jsonl(os.path.join(dir_path, "sft_test.jsonl")),
        "rl_train":  _load_jsonl(os.path.join(dir_path, "rl_train.jsonl")),
        "rl_val":    _load_jsonl(os.path.join(dir_path, "rl_val.jsonl")),
        "rl_test":   _load_jsonl(os.path.join(dir_path, "rl_test.jsonl")),
    }
