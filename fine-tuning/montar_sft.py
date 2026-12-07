"""Monta o dataset de SFT da destilação a partir das respostas do professor.

Lê o .jsonl de gerar_professor_openrouter.py (um registro por questão: `reasoning` é a
resposta à 1ª chamada do CausalCoT, `final` a resposta à 2ª) e o gabarito:

  prompt     = só a pergunta (background + given_info + question), sem Steps nem instrução
  completion = "<think>\\n{reasoning}\\n</think>\\n\\n{Yes|No}"

Entram só as respostas do professor que
  - acertam o gabarito (prediction == answer);
  - não foram cortadas pelo limite de tokens (finish_reason "length" em alguma chamada):
    são os loops em que o modelo chuta o Yes/No depois de esgotar o limite;
  - têm o grafo exato (SHD = 0), para não ensinar "resposta certa pelo motivo errado".
    --manter-grafo-errado desliga esse filtro;
  - têm a completion com até --max-tokens-resposta tokens no tokenizer do aluno (padrão 1500).
    Os exemplos mais longos são quase-loops que fecharam perto do limite do professor (4000);
    treinar neles fez o aluno entrar em loop (58/900 cortadas em 8000 tokens no CLadder).
    Com 1500 + o prompt mais longo (~313) tudo cabe no --max-length 2048 de treinar_lora.py,
    sem exemplo cortado antes do </think>. 0 desliga esse filtro.

Saída no formato prompt-completion conversacional do TRL:

  treino_<N>/sft_train.jsonl, treino_<N>/sft_val.jsonl

    uv run python fine-tuning/montar_sft.py
"""
import argparse
import collections
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from montar_treino import pergunta  # noqa: E402

PROFESSOR = "professor/deepseek_deepseek-v4.1-flash-1017_novita_fp8.jsonl"
TOKENIZER = "LiquidAI/LFM3-1.7B"  # o aluno (mesmo BASE de treinar_lora.py)


def completion(reasoning, answer):
    return f"<think>\n{reasoning.strip()}\n</think>\n\n{answer}"


def motivo_descarte(r, row, manter_grafo_errado, max_tokens, n_tokens):
    if r is None:
        return "sem resposta"
    if "length" in r["finish_reason"]:
        return "truncada"
    if r["prediction"] != row["answer"]:
        return "erro do professor"
    if r["shd"] != 0 and not manter_grafo_errado:
        return "grafo errado (resposta certa)"
    if max_tokens and n_tokens(completion(r["reasoning"], row["answer"].capitalize())) > max_tokens:
        return f"completion > {max_tokens} tokens"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dir", type=Path, default=HERE / "treino_1500")
    parser.add_argument("--professor", type=Path,
                        help=f"respostas do professor (padrão: <dir>/{PROFESSOR})")
    parser.add_argument("--manter-grafo-errado", action="store_true",
                        help="aceita respostas certas com SHD > 0")
    parser.add_argument("--max-tokens-resposta", type=int, default=1500,
                        help="descarta completions mais longas que isso no tokenizer do aluno "
                             "(padrão 1500; 0 desliga)")
    parser.add_argument("--tokenizer", default=TOKENIZER,
                        help=f"tokenizer usado na contagem (padrão: {TOKENIZER})")
    parser.add_argument("--val", type=float, default=0.05, help="fração de validação")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    gold = json.loads((args.dir / "gabarito.json").read_text(encoding="utf-8"))
    professor = args.professor or args.dir / PROFESSOR
    answers = {}
    with professor.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                r = json.loads(line)
                answers[r["question_id"]] = r
    models = collections.Counter(r["resolved_model"] for r in answers.values())
    print(f"professor: {professor.name} ({len(answers)} respostas; {dict(models)})")

    n_tokens = None
    if args.max_tokens_resposta:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        n_tokens = lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"])  # noqa: E731

    kept, dropped = [], collections.Counter()
    for row in gold:
        r = answers.get(row["question_id"])
        motivo = motivo_descarte(r, row, args.manter_grafo_errado, args.max_tokens_resposta,
                                 n_tokens)
        if motivo:
            dropped[motivo] += 1
        else:
            kept.append((row, r))

    # Validação estratificada por (rung, query_type).
    rng = random.Random(args.seed)
    cells = collections.defaultdict(list)
    for item in kept:
        cells[(item[0]["meta"]["rung"], item[0]["meta"]["query_type"])].append(item)
    val_ids = set()
    for key in sorted(cells):
        items = cells[key]
        k = round(len(items) * args.val)
        val_ids.update(row["question_id"] for row, _ in rng.sample(items, k))

    splits = {"train": [], "val": []}
    for row, r in kept:
        ex = {"question_id": row["question_id"],
              "prompt": [{"role": "user", "content": pergunta(row)}],
              "completion": [{"role": "assistant",
                              "content": completion(r["reasoning"], row["answer"].capitalize())}]}
        splits["val" if row["question_id"] in val_ids else "train"].append(ex)

    for name, exs in splits.items():
        with (args.dir / f"sft_{name}.jsonl").open("w", encoding="utf-8") as f:
            for ex in exs:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    meta = {row["question_id"]: row for row in gold}
    print(f"aproveitadas: {len(kept)}/{len(gold)}; descartadas: {dict(dropped)}")
    for name, exs in splits.items():
        rows = [meta[e["question_id"]] for e in exs]
        print(f"{name}: {len(exs)} -> {args.dir.name}/sft_{name}.jsonl")
        print(f"  rung: {dict(sorted(collections.Counter(r['meta']['rung'] for r in rows).items()))}")
        print(f"  resposta: {dict(collections.Counter(r['answer'] for r in rows))}")
        print(f"  query_type: {dict(sorted(collections.Counter(r['meta']['query_type'] for r in rows).items()))}")
    print("\nexemplo:\n" + json.dumps(splits["train"][0], ensure_ascii=False, indent=1)[:2000])


if __name__ == "__main__":
    main()
