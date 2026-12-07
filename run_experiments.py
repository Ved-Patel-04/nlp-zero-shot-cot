"""Batched zero-shot CoT reproduction using the original authors' datasets and parser."""
import argparse, ast, gc, hashlib, json, random, re, time, urllib.request
from decimal import Decimal, InvalidOperation
from pathlib import Path
from types import SimpleNamespace

BASE = 'https://raw.githubusercontent.com/kojima-takeshi188/zero_shot_cot/main/'
MODELS = ['Qwen/Qwen2.5-1.5B-Instruct', 'Qwen/Qwen2.5-3B-Instruct']
TRIGGERS = {'direct': 'The answer (arabic numerals) is',
            'cot': "Let's think step by step.",
            'paraphrase': 'Reason through the problem one step at a time.'}
EXTRACT = '\nTherefore, the answer (arabic numerals) is'
PATHS = {'gsm8k': 'dataset/grade-school-math/test.jsonl', 'svamp': 'dataset/SVAMP/SVAMP.json'}

def download(path, cache):
    dest = cache / path
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(BASE + path, timeout=90) as r:
            data = r.read()
        dest.write_bytes(data)
    return dest

def load_author_parser(cache):
    # Extract only the original numeric cleansing function, avoiding obsolete API imports.
    path = download('utils.py', cache)
    tree = ast.parse(path.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'answer_cleansing')
    namespace = {'re': re, 'print': lambda *args, **kwargs: None}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['answer_cleansing']

def normalize(value):
    try:
        x = Decimal(str(value).strip().replace(',', ''))
        return format(x.normalize(), 'f') if x.is_finite() else None
    except (InvalidOperation, ValueError):
        return None

def sample_data(name, n, cache):
    path = download(PATHS[name], cache)
    if name == 'gsm8k':
        raw = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        records = [{'id': str(i), 'question': r['question'].strip(), 'gold': normalize(r['answer'].split('####')[-1])} for i,r in enumerate(raw)]
    else:
        raw = json.loads(path.read_text())
        records = [{'id': str(i), 'question': r['Body'].strip()+' '+r['Question'].strip(), 'gold': normalize(r['Answer'])} for i,r in enumerate(raw)]
    assert len(records) == {'gsm8k':1319, 'svamp':1000}[name], (name, len(records))
    assert all(r['gold'] is not None for r in records)
    random.Random(42).shuffle(records)
    return records[:n]

def append_jsonl(path, rows):
    with path.open('a', encoding='utf8') as f:
        for row in rows: f.write(json.dumps(row, ensure_ascii=False)+'\n')
        f.flush()

def read_jsonl(path):
    if not path.exists(): return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def prompt(tokenizer, question, prefix):
    return tokenizer.apply_chat_template([{'role':'user','content':'Q: '+question},
        {'role':'assistant','content':'A: '+prefix}], tokenize=False, continue_final_message=True)

def run(args):
    import torch, transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    if not torch.cuda.is_available(): raise RuntimeError('Select a GPU runtime before running.')
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    cache = out/'source_cache'; parser = load_author_parser(cache)
    data = {d:sample_data(d,args.n,cache) for d in PATHS}
    (out/'sample.json').write_text(json.dumps(data,indent=2))
    path = out/'predictions.jsonl'
    previous = read_jsonl(path)
    if any(r['precision'] != args.precision for r in previous): raise ValueError('Use a new output folder for a different precision.')
    seen = {(r['model'],r['dataset'],r['condition'],r['id']) for r in previous}
    gpu = torch.cuda.get_device_name(0)
    manifest = {'seed':42,'target_n':args.n,'gpu':gpu,'precision':args.precision,'batch_size':args.batch,
        'torch':torch.__version__,'transformers':transformers.__version__,
        'source_sha256':{p:hashlib.sha256((cache/p).read_bytes()).hexdigest() for p in ['utils.py',*PATHS.values()]},
        'reasoning_limit':128,'answer_limit':32,'triggers':TRIGGERS}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(manifest,flush=True)
    for model_id in MODELS:
        if all((model_id,d,c,r['id']) in seen for d,rs in data.items() for r in rs for c in TRIGGERS): continue
        start = time.monotonic()
        tok = AutoTokenizer.from_pretrained(model_id,padding_side='left')
        if tok.pad_token_id is None: tok.pad_token = tok.eos_token
        kw = {'torch_dtype':torch.float16,'device_map':{'':0}}
        if args.precision == '4bit':
            kw['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(model_id,**kw).eval()
        revision = getattr(model.config,'_commit_hash',None)
        eos_ids = model.generation_config.eos_token_id
        eos_ids = set(eos_ids if isinstance(eos_ids,list) else [eos_ids])
        def generate(prompts, limit):
            inputs = tok(prompts,return_tensors='pt',padding=True,add_special_tokens=False).to('cuda')
            with torch.inference_mode():
                outputs = model.generate(**inputs,max_new_tokens=limit,do_sample=False,pad_token_id=tok.pad_token_id)
            results = []
            for row in outputs[:,inputs['input_ids'].shape[1]:].tolist():
                stop = next((i for i,t in enumerate(row) if t in eos_ids),None)
                actual = row if stop is None else row[:stop]
                results.append((tok.decode(actual,skip_special_tokens=True),stop is None and len(row)>=limit,len(actual)))
            return results
        for offset in range(0,args.n,args.batch):
            for dataset,records in data.items():
                for cond,trigger in TRIGGERS.items():
                    chunk = [r for r in records[offset:offset+args.batch] if (model_id,dataset,cond,r['id']) not in seen]
                    if not chunk: continue
                    tick = time.monotonic()
                    prompts = [prompt(tok,r['question'],trigger) for r in chunk]
                    if cond == 'direct':
                        reason = [('',False,0)]*len(chunk)
                        answers = generate(prompts,32)
                    else:
                        reason = generate(prompts,128)
                        answers = generate([p+rr[0]+EXTRACT for p,rr in zip(prompts,reason)],32)
                    elapsed = time.monotonic()-tick
                    rows = []
                    for r,rr,aa,p in zip(chunk,reason,answers,prompts):
                        raw = parser(SimpleNamespace(dataset=dataset,method='zero_shot' if cond=='direct' else 'zero_shot_cot'),aa[0])
                        pred = normalize(raw)
                        rows.append(dict(r,model=model_id,model_revision=revision,dataset=dataset,condition=cond,precision=args.precision,
                            prompt=p,reasoning=rr[0],reasoning_hit_limit=rr[1],reasoning_tokens=rr[2],
                            answer_text=aa[0],answer_hit_limit=aa[1],answer_tokens=aa[2],prediction=pred,
                            correct=pred is not None and pred==r['gold'],seconds=elapsed/len(chunk)))
                    append_jsonl(path,rows)
                    seen.update((r['model'],r['dataset'],r['condition'],r['id']) for r in rows)
                    print(f'{model_id.split("/")[-1]} {dataset} {cond}: {offset+len(chunk)}/{args.n} | {elapsed:.1f}s',flush=True)
        print(f'{model_id}: session seconds {time.monotonic()-start:.1f}',flush=True)
        del model, tok; gc.collect(); torch.cuda.empty_cache()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--n',type=int,default=30,choices=range(1,151),metavar='1..150'); p.add_argument('--batch',type=int,default=16); p.add_argument('--output',default='results'); p.add_argument('--precision',choices=['4bit','fp16'],default='4bit'); args=p.parse_args(); run(args)
if __name__=='__main__': main()
