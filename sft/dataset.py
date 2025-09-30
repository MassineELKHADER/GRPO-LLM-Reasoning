import json, torch

def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f]

def examples_to_samples(examples, system_prompt):
    samples = []
    for ex in examples:
        q = ex["question"].strip()
        a = ex.get("answer")
        target = f"<think> </think> <answer>{a}</answer>"
        prompt = (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{q}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        samples.append({"prompt": prompt, "target": target})
    return samples

class SFTDataset(torch.utils.data.Dataset):
    def __init__(self, samples, tokenizer, max_length=512):
        self.samples = samples
        self.tok = tokenizer
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "right"
        self.max_length = max_length
        self.pad_id = self.tok.pad_token_id

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        p_ids = self.tok(item["prompt"], add_special_tokens=False).input_ids
        t_ids = self.tok(item["target"], add_special_tokens=False).input_ids

        ids   = (p_ids + t_ids)[: self.max_length]
        labs  = ([-100]*len(p_ids) + t_ids)[: self.max_length]
        attn  = [1]*len(ids)

        # pad to fixed length
        pad_len = self.max_length - len(ids)
        if pad_len > 0:
            ids  = ids  + [self.pad_id]*pad_len
            labs = labs + [-100]*pad_len
            attn = attn + [0]*pad_len

        return {
            "input_ids":      torch.tensor(ids,  dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels":         torch.tensor(labs, dtype=torch.long),
        }
