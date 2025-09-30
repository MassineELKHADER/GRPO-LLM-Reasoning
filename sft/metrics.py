import re, numpy as np

def extract_answer(text):
    m = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    return m.group(1).strip() if m else None

def compute_metrics_builder(tokenizer):
    def compute_metrics(eval_pred):
        preds_logits, labels = eval_pred
        preds = preds_logits.argmax(-1)

        outs, refs = [], []
        for p, l in zip(preds, labels):
            # positions where we have supervision (labels != -100)
            valid = np.where(l != -100)[0]           # np.where to 1D indices
            if valid.size == 0:
                continue
            s = int(valid[0])                        # first supervised token

            pred_text = tokenizer.decode(p[s:], skip_special_tokens=True)
            # convert supervised labels back to tokens
            l_slice = l[s:]
            l_slice = np.where(l_slice == -100, tokenizer.pad_token_id, l_slice)
            ref_text  = tokenizer.decode(l_slice.tolist(), skip_special_tokens=True)

            outs.append(extract_answer(pred_text))
            refs.append(extract_answer(ref_text))

        ok = [int(o is not None and r is not None and o == r) for o, r in zip(outs, refs)]
        return {"exact_match": float(np.mean(ok)) if ok else 0.0}
    return compute_metrics
