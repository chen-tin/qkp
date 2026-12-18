"""Phase 2 base-model signal check (docs/llm_rl_decoder_experiment.md), no training.

Samples the base model on the training prompts and scores every completion
with the registered reward. Go/no-go: >= 20% valid completions and nonzero
within-group reward variance on >= half the prompts. Also records generation
and reward wall time for the Phase 1 rule-3 cost projection.

Intended for the CUDA host (needs `transformers` and the model weights):
  QKP_LLM_ENV_CONFIG=rl/llm_env/configs/train.json \\
  python -m experiments.llm_env_signal_check --prompts results/llm_env/prompts/<digest>/train.jsonl \\
      --model Qwen/Qwen2.5-Coder-1.5B-Instruct --device cuda
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np

from experiments.qutip_reference import save, sha

ROOT = Path(__file__).resolve().parents[1]
MIN_VALID, MIN_VARIED = .20, .5


def generate(model_id, revision, prompts, samples, max_new_tokens, temperature, device, seed):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision,
                                                 dtype=torch.bfloat16 if device == 'cuda' else torch.float32).to(device)
    model.eval()
    out, tokens = [], []
    for p in prompts:
        text = tok.apply_chat_template([{'role': 'user', 'content': p}], tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors='pt').to(device)
        with torch.no_grad():
            g = model.generate(**ids, do_sample=True, temperature=temperature, top_p=1.0, max_new_tokens=max_new_tokens,
                               num_return_sequences=samples, pad_token_id=tok.eos_token_id)
        new = g[:, ids['input_ids'].shape[1]:]
        out.append(tok.batch_decode(new, skip_special_tokens=True))
        tokens.append([int((row != tok.eos_token_id).sum()) for row in new])
    return out, tokens, getattr(model.config, '_commit_hash', None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--prompts', required=True)
    ap.add_argument('--model', default='Qwen/Qwen2.5-Coder-1.5B-Instruct')
    ap.add_argument('--revision', default=None)
    ap.add_argument('--samples', type=int, default=8)
    ap.add_argument('--max-new-tokens', type=int, default=1500)
    ap.add_argument('--temperature', type=float, default=1.)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--seed', type=int, default=26120702)
    args = ap.parse_args()
    from rl.llm_env.reward import scorer
    rows = [json.loads(l) for l in Path(args.prompts).read_text().splitlines() if l.strip()]
    cfg = {**vars(args), 'prompts_sha256': sha(Path(args.prompts)), 'reward_config': os.environ.get('QKP_LLM_ENV_CONFIG')}
    digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    out = ROOT/'results'/'llm_env'/'signal_check'/digest
    save(out/'manifest.json', {'config': cfg, 'reward_config': json.loads(Path(cfg['reward_config']).read_text()),
                               'machine': platform.platform(), 'started': time.strftime('%Y-%m-%dT%H:%M:%S%z')})
    tick = time.monotonic()
    texts, tokens, model_commit = generate(args.model, args.revision, [r['prompt'] for r in rows], args.samples,
                                           args.max_new_tokens, args.temperature, args.device, args.seed)
    gen_seconds = time.monotonic()-tick
    sc = scorer();per_prompt = []
    tick = time.monotonic()
    for r, group in zip(rows, texts):
        rewards = sc.score([r['prompt']]*len(group), group, [r['condition_id']]*len(group))
        per_prompt.append({'condition_id': r['condition_id'], 'variant': r['variant'], 'rewards': rewards,
                           'valid': int(sum(x > -1.5 for x in rewards)), 'std': float(np.std(rewards))})
    reward_seconds = time.monotonic()-tick
    flat = [x for p in per_prompt for x in p['rewards']]
    valid = float(np.mean([x > -1.5 for x in flat]))
    varied = float(np.mean([p['std'] > 0 for p in per_prompt]))
    save(out/'completions.json', {'rows': rows, 'completions': texts, 'tokens': tokens})
    save(out/'result.json', {'per_prompt': per_prompt, 'valid_fraction': valid, 'varied_fraction': varied,
                             'mean_reward': float(np.mean(flat)), 'model_commit': model_commit,
                             'generation_seconds': gen_seconds, 'reward_seconds': reward_seconds,
                             'completions': len(flat), 'go': bool(valid >= MIN_VALID and varied >= MIN_VARIED),
                             'rule': {'min_valid': MIN_VALID, 'min_varied_prompts': MIN_VARIED}})
    sc.close()
    print(json.dumps({'out': str(out.relative_to(ROOT)), 'valid': valid, 'varied': varied,
                      'generation_s': round(gen_seconds), 'reward_s': round(reward_seconds)}))


if __name__ == '__main__':
    main()
