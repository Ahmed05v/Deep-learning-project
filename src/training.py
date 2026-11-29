import argparse

import torch
from transformers import AutoTokenizer, BartForConditionalGeneration, set_seed

from src.model import EnhancedBARTSummarizer


def main():
    from datasets import load_dataset

    parser = argparse.ArgumentParser(description="Train the experimental BART summarizer")
    parser.add_argument("--model", default="facebook/bart-base")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="checkpoints/experimental")
    args = parser.parse_args()
    if args.samples < 1 or args.epochs < 1:
        parser.error("--samples and --epochs must be positive")
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    bart = BartForConditionalGeneration.from_pretrained(args.model)
    model = EnhancedBARTSummarizer(bart).to(device)
    dataset = load_dataset("cnn_dailymail", "3.0.0", split=f"train[:{args.samples}]")
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    model.train()
    for epoch in range(args.epochs):
        total = 0.0
        for row in dataset:
            source = tokenizer(row["article"], truncation=True, max_length=512, return_tensors="pt").to(device)
            target = tokenizer(text_target=row["highlights"], truncation=True, max_length=128, return_tensors="pt")
            optimizer.zero_grad(set_to_none=True)
            loss = model(source.input_ids, source.attention_mask, target.input_ids.to(device))["loss"]
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"Epoch {epoch + 1}: mean training loss {total / len(dataset):.4f}")
    model.save_checkpoint(args.output)
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
