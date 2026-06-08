import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
import numpy as np
from tqdm import tqdm
import os
import argparse

def compute_kl(p_logits, q_logits):
    # p is instruct, q is base
    # Using log_softmax for numerical stability
    p_log_prob = torch.nn.functional.log_softmax(p_logits, dim=-1)
    q_log_prob = torch.nn.functional.log_softmax(q_logits, dim=-1)
    p_prob = torch.exp(p_log_prob)
    
    kl = torch.sum(p_prob * (p_log_prob - q_log_prob), dim=-1)
    return kl

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--instruct_model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--samples_per_dataset", type=int, default=25)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    base_model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.float16, device_map="auto")
    instruct_model = AutoModelForCausalLM.from_pretrained(args.instruct_model, torch_dtype=torch.float16, device_map="auto")
    
    datasets = {
        "alpaca": "datasets/alpaca_sample.json",
        "gsm8k": "datasets/gsm8k_sample.json"
    }
    
    all_results = []
    
    for ds_name, ds_path in datasets.items():
        print(f"Processing {ds_name}...")
        with open(ds_path, "r") as f:
            data = [json.loads(line) for line in f]
        
        for i, item in enumerate(tqdm(data[:args.samples_per_dataset])):
            # For Alpaca, we use the 'text' field which contains instruction + response
            # For GSM8K, we might need to format it or use what's there
            if ds_name == "alpaca":
                text = item["text"]
            else:
                # GSM8K format: {"question": "...", "answer": "..."}
                text = f"Question: {item['question']}\nAnswer: {item['answer']}"
            
            inputs = tokenizer(text, return_tensors="pt").to(device)
            seq_len = inputs["input_ids"].size(1)
            
            if seq_len > 512:
                inputs = {k: v[:, :512] for k, v in inputs.items()}
                seq_len = 512

            with torch.no_grad():
                base_outputs = base_model(**inputs, output_hidden_states=True)
                instruct_outputs = instruct_model(**inputs)
                
                base_logits = base_outputs.logits[0] 
                instruct_logits = instruct_outputs.logits[0]
                
                # Use middle layer (approx 1/2 of layers)
                num_layers = len(base_outputs.hidden_states)
                mid_layer = num_layers // 2
                hidden_states = base_outputs.hidden_states[mid_layer][0] 
                
                kl = compute_kl(instruct_logits, base_logits)
                
                tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
                
                for t in range(len(tokens)):
                    all_results.append({
                        "dataset": ds_name,
                        "token": tokens[t],
                        "kl": kl[t].item(),
                        "hidden_state": hidden_states[t].cpu().to(torch.float32).numpy().tolist(),
                        "sample_idx": i,
                        "token_idx": t
                    })
    
    os.makedirs("results", exist_ok=True)
    output_path = "results/divergence_data.json"
    print(f"Saving {len(all_results)} tokens to {output_path}...")
    with open(output_path, "w") as f:
        json.dump(all_results, f)
    print("Done.")

if __name__ == "__main__":
    main()
