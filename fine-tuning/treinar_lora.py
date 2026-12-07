"""Destila o CausalCoT do professor no LFM3-1.7B com LoRA sobre o modelo BF16 (TRL SFT).

Dados: fine-tuning/treino_1500/sft_{train,val}.jsonl (de montar_sft.py), formato
prompt-completion conversacional; a loss é só na completion (<think>passo1</think> Yes/No).
No fim, funde o LoRA na base e salva o modelo BF16 + tokenizer em --output.
Checkpoints e modelo ficam fora do OneDrive e do C: (padrão E:\\pln_modelos, ou $PLN_MODELOS).

    uv run python fine-tuning/treinar_lora.py --max-steps 5      # smoke test
    uv run python fine-tuning/treinar_lora.py
"""
import argparse
import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "LiquidAI/LFM3-1.7B"
OUT = Path(os.environ.get("PLN_MODELOS", "/mnt/e/pln_modelos"))


def check_template(tokenizer, example):
    """Confere que o template não duplica o <think> nem apaga o raciocínio da resposta final,
    e que o texto do prompt é prefixo da conversa inteira (é assim que o TRL separa a loss)."""
    prompt = tokenizer.apply_chat_template(example["prompt"], tokenize=False,
                                           add_generation_prompt=True)
    full = tokenizer.apply_chat_template(example["prompt"] + example["completion"],
                                         tokenize=False)
    print("---- prompt renderizado ----\n" + prompt)
    print("---- conversa completa (fim) ----\n" + full[len(prompt) - 40:][-1200:])
    passo1 = example["completion"][0]["content"].split("</think>")[0].removeprefix("<think>\n")
    problems = []
    if not full.startswith(prompt):
        problems.append("o prompt de geração não é prefixo da conversa completa")
    if passo1.strip()[:200] not in full:
        problems.append("o raciocínio (passo1) sumiu da resposta renderizada")
    if full.count("<think>") != 1:
        problems.append(f"{full.count('<think>')} ocorrências de <think> (esperado 1)")
    if problems:
        raise SystemExit("template incompatível: " + "; ".join(problems))
    print("---- template ok ----")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=HERE / "treino_1500")
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--output", type=Path, default=OUT / "lfm3-1.7b-causalcot")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-steps", type=int, default=-1, help="smoke test (não salva o modelo)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    data = load_dataset("json", data_files={s: str(args.data / f"sft_{s}.jsonl")
                                            for s in ("train", "val")})
    data = data.remove_columns("question_id")
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    check_template(tokenizer, data["train"][0])

    lengths = [len(tokenizer(tokenizer.apply_chat_template(ex["prompt"] + ex["completion"],
                                                           tokenize=False),
                             add_special_tokens=False)["input_ids"])
               for ex in data["train"]]
    print(f"tokens por exemplo: máx {max(lengths)}, mediana {sorted(lengths)[len(lengths) // 2]}; "
          f"acima de {args.max_length}: {sum(n > args.max_length for n in lengths)}")

    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16,
                                                 device_map="cuda")
    smoke = args.max_steps > 0
    run_dir = OUT / ("checkpoints_smoke" if smoke else "checkpoints") / args.output.name
    # transformers 5 não tem mais warmup_ratio: 5% dos passos de otimização.
    total_steps = (args.max_steps if smoke else
                   math.ceil(len(data["train"]) / (args.batch * args.grad_accum)) * args.epochs)
    warmup = max(1, round(0.05 * total_steps))
    config = SFTConfig(
        output_dir=str(run_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup,
        max_length=args.max_length,
        completion_only_loss=True,
        bf16=True,
        logging_steps=5,
        eval_strategy="steps" if smoke else "epoch",
        eval_steps=args.max_steps if smoke else None,
        save_strategy="no" if smoke else "epoch",
        save_total_limit=1,
        report_to="none",
        seed=args.seed,
    )
    lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                      target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=model, args=config, train_dataset=data["train"],
                         eval_dataset=data["val"], processing_class=tokenizer, peft_config=lora)
    trainer.model.print_trainable_parameters()
    trainer.train()
    metrics = trainer.evaluate()
    print(json.dumps({"eval": metrics, "log": trainer.state.log_history}, indent=1))
    if smoke:
        return

    merged = trainer.model.merge_and_unload().to(torch.bfloat16)
    args.output.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(args.output, safe_serialization=True)
    tokenizer.save_pretrained(args.output)
    (args.output / "treino.json").write_text(json.dumps(
        {"base": args.base, "args": {k: str(v) for k, v in vars(args).items()},
         "log": trainer.state.log_history}, indent=1), encoding="utf-8")
    print(f"modelo BF16 fundido salvo em {args.output}")


if __name__ == "__main__":
    main()
