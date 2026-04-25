"""
Run your fine-tuned model locally or in Colab.

Usage:
  python infer.py                        # interactive prompt
  python infer.py --desc "your text"     # single description
"""

import argparse

SYSTEM = (
    "You are a product description quality evaluator. "
    "Given a product description, output a Label (Descriptive or Generic) "
    "and an Explanation of why."
)

def load_model(adapter_path: str = "./adapter"):
    from unsloth import FastLanguageModel
    model, tokenizer = FastLanguageModel.from_pretrained(
        adapter_path,
        max_seq_length=512,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    return model, tokenizer


def evaluate(description: str, model, tokenizer) -> str:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user",   "content": description},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, return_tensors="pt", add_generation_prompt=True
    ).to(model.device)

    outputs = model.generate(
        inputs,
        max_new_tokens=200,
        temperature=0.1,
        do_sample=True,
    )
    return tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", default="./adapter", help="Path to saved adapter")
    parser.add_argument("--desc", default=None, help="Description to evaluate (optional)")
    args = parser.parse_args()

    print("Loading model...")
    model, tokenizer = load_model(args.adapter)
    print("Ready.\n")

    if args.desc:
        print(f"Input:  {args.desc}")
        print(f"Output: {evaluate(args.desc, model, tokenizer)}")
    else:
        print("Type a product description and press Enter. Type 'quit' to exit.\n")
        while True:
            desc = input("Description: ").strip()
            if desc.lower() in ("quit", "exit", "q"):
                break
            if not desc:
                continue
            result = evaluate(desc, model, tokenizer)
            print(f"\n{result}\n")


if __name__ == "__main__":
    main()
