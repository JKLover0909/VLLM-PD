"""Offline NF4 inference, evaluation and supervised adapter training on the Dev GPU."""
import argparse
import json
import os
import random
import time
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig,
    get_cosine_schedule_with_warmup, set_seed,
)

from .cases import EXPLAIN, ROUTE, dataset
from .evaluate import prediction, summarize
from .routing import route_probes, route_training
from .transfer import exercises

SEED = 42


def load_model(path, adapter=None):
    from peft import PeftModel

    if os.getenv("MEIBOOK_ALLOW_GPU") != "1" or not torch.cuda.is_available():
        raise RuntimeError("Run with MEIBOOK_ALLOW_GPU=1 on the Dev GPU")
    torch.cuda.set_per_process_memory_fraction(0.75)
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
    config = json.loads((path / "config.json").read_text())
    options = {}
    if "quantization_config" not in config:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, device_map={"": 0}, dtype=torch.bfloat16,
        attn_implementation="sdpa", **options,
    )
    if adapter:
        model = PeftModel.from_pretrained(model, str(adapter.resolve()), is_trainable=False)
    model.eval()
    print(f"Loaded {path.name} on {torch.cuda.get_device_name()} "
          f"({torch.cuda.memory_allocated() / 2**30:.2f} GiB)", flush=True)
    return tokenizer, model


def prompt(tokenizer, messages):
    return tokenizer.apply_chat_template(
        messages, tokenize=False, enable_thinking=False, add_generation_prompt=True,
    )


@torch.inference_mode()
def generate(tokenizer, model, conversations, max_tokens):
    texts = [prompt(tokenizer, messages) for messages in conversations]
    batch = tokenizer(texts, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
    generation = GenerationConfig(
        max_new_tokens=max_tokens, do_sample=False, use_cache=True,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
    )
    outputs = model.generate(**batch, generation_config=generation, use_model_defaults=False)
    return [text.strip() for text in tokenizer.batch_decode(
        outputs[:, batch.input_ids.size(1):], skip_special_tokens=True,
    )]


def evaluate(tokenizer, model, out, batch_size, routing_only=False):
    rows = []
    cases = list(dataset(test=True))
    if routing_only:
        cases = [case for case in cases if case.task == "routing"]
        replay_size = len(cases)
        cases.extend(route_probes())
    else:
        cases.extend(exercises())
    name = out.name
    start = time.perf_counter()
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for i in range(0, len(cases), batch_size):
            batch = cases[i:i + batch_size]
            before = time.perf_counter()
            answers = generate(tokenizer, model, [case.messages() for case in batch],
                               128 if any(case.required for case in batch) else 48)
            elapsed = time.perf_counter() - before
            for case, answer in zip(batch, answers, strict=True):
                row = prediction(case, answer, name, elapsed, len(batch))
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"Evaluated {len(rows)}/{len(cases)} ({elapsed:.2f}s)", flush=True)
    stats = summarize(rows)
    if routing_only:
        stats["replay"] = summarize(rows[:replay_size])
        stats["new"] = summarize(rows[replay_size:])
    return {**stats, "seconds": time.perf_counter() - start}


def encode(tokenizer, case):
    prefix = tokenizer.encode(prompt(tokenizer, case.messages()), add_special_tokens=False)
    answer = tokenizer.encode(case.answer, add_special_tokens=False) + [tokenizer.eos_token_id]
    return prefix, answer


def training_batch(batch, pad):
    # Right-align the final EOS across rows to project only the completion window.
    width = max(len(prefix) + len(answer) for prefix, answer in batch) - 1
    window = max(len(answer) for _, answer in batch)
    inputs, labels, masks = [], [], []
    for prefix, answer in batch:
        tokens = prefix + answer[:-1]
        padding = width - len(tokens)
        inputs.append([pad] * padding + tokens)
        masks.append([0] * padding + [1] * len(tokens))
        labels.append([-100] * (window - len(answer)) + answer)
    return torch.tensor(inputs), torch.tensor(masks), torch.tensor(labels)


def train(tokenizer, model, out, batch_size, learning_rate, routing_only=False):
    from peft import LoraConfig, get_peft_model

    if (out / "adapter").exists():
        raise FileExistsError("Use a fresh --out for each training run")
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    ))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    model.print_trainable_parameters()
    cases = route_training() if routing_only else dataset()
    examples = [encode(tokenizer, case) for case in cases]
    random.Random(SEED).shuffle(examples)
    batches = [examples[i:i + batch_size] for i in range(0, len(examples), batch_size)]
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=learning_rate)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, len(batches) // 20), len(batches))
    losses = []
    start = time.perf_counter()
    for step, batch in enumerate(batches, 1):
        inputs, mask, labels = training_batch(batch, tokenizer.pad_token_id)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=inputs.cuda(), attention_mask=mask.cuda(),
                           use_cache=False, logits_to_keep=labels.size(1)).logits
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.cuda().flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())
        del logits, loss
        if step == 1 or step % 10 == 0 or step == len(batches):
            recent = losses[-10:]
            print(f"{step}/{len(batches)} loss={sum(recent)/len(recent):.4f} "
                  f"time={time.perf_counter()-start:.1f}s "
                  f"peak={torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)
    model.save_pretrained(out / "adapter", safe_serialization=True)
    return {"seconds": time.perf_counter() - start, "examples": len(examples),
            "routing_only": routing_only,
            "steps": len(batches), "loss": losses, "seed": SEED, "learning_rate": learning_rate}


def ask(tokenizer, model, question, route):
    """Expose the adapter to LiteLLM in this CLI process only."""
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    import litellm
    from .evaluate import validated_decision

    class FactoryModel(litellm.CustomLLM):
        def completion(self, model_response, messages, **kwargs):
            content = generate(tokenizer, model, [messages], 48 if route else 128)[0]
            model_response.choices[0].message.content = content
            model_response.model = kwargs["model"]
            return model_response

    litellm.custom_provider_map = [{"provider": "factory", "custom_handler": FactoryModel()}]
    messages = [{"role": "system", "content": ROUTE if route else EXPLAIN},
                {"role": "user", "content": question}]
    response = litellm.completion(model="factory/qwen3", messages=messages, stream=False)
    text = response.choices[0].message.content
    if route:
        return json.dumps(validated_decision(question, text), ensure_ascii=False)
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("train", "eval", "ask"))
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--question")
    parser.add_argument("--route", action="store_true")
    parser.add_argument("--routing-only", action="store_true", help="Train or benchmark the routing adapter")
    args = parser.parse_args()
    if args.routing_only and args.mode == "ask":
        parser.error("Use --route when asking a routing question")
    if args.mode == "train" and args.adapter:
        parser.error("Training starts from a base model")
    if args.adapter:
        metadata = args.adapter.parent / "train.json"
        if metadata.is_file() and json.loads(metadata.read_text()).get("routing_only"):
            if args.mode == "ask" and not args.route:
                parser.error("Routing adapter requires --route")
            if args.mode == "eval":
                args.routing_only = True
    if args.mode != "ask" and (not args.out or args.batch < 1):
        parser.error("Specify --out and a positive batch size")
    if args.mode == "ask" and (not args.question or len(args.question) > 1024):
        parser.error("Provide --question with 1 to 1024 characters")
    tokenizer, model = load_model(args.model, args.adapter)
    if args.mode == "ask":
        print(ask(tokenizer, model, args.question, args.route))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    if args.mode == "train":
        stats = train(tokenizer, model, args.out, args.batch, args.lr, args.routing_only)
    else:
        stats = evaluate(tokenizer, model, args.out, args.batch, args.routing_only)
    stats.update(base=str(args.model), adapter=str(args.adapter) if args.adapter else None,
                 batch_size=args.batch, gpu=torch.cuda.get_device_name(),
                 peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20),
                 peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20))
    (args.out / f"{args.mode}.json").write_text(json.dumps(stats, indent=2) + "\n")
    print({k: v for k, v in stats.items() if k != "loss"})


if __name__ == "__main__":
    main()
