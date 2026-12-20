import data_loader
import llm
import numpy as np
from gpt_download import download_and_load_gpt2
import torch
import tiktoken
import llm_train


def assign(left,right):
    if left.shape != right.shape:
        raise ValueError(f"Shape mismatch. {left.shape} != {right.shape}")

    return torch.nn.Parameter(torch.tensor(right))


def load_weights_into_binayak(gptBinayak,params):
    gptBinayak.positional_embedding.weight = assign(gptBinayak.positional_embedding.weight,params['wpe'])
    gptBinayak.token_embedding.weight = assign(gptBinayak.token_embedding.weight,params['wte'])

    for b in range(len(params['blocks'])):
        #unpacking q,k,v weights from pretrained 
        q_w,k_w,v_w  = np.split(
                (params["blocks"][b]["attn"]["c_attn"])["w"],3,axis=-1)

        
        gptBinayak.transformer_blocks[b].mha.W_q.weight = assign(
            gptBinayak.transformer_blocks[b].mha.W_q.weight,q_w.T)
        gptBinayak.transformer_blocks[b].mha.W_k.weight = assign(
            gptBinayak.transformer_blocks[b].mha.W_k.weight,k_w.T)

        gptBinayak.transformer_blocks[b].mha.W_v.weight = assign(
            gptBinayak.transformer_blocks[b].mha.W_v.weight,v_w.T)

        q_b,k_b,v_b  = np.split(
                (params["blocks"][b]["attn"]["c_attn"])["b"],3,axis=-1)

        
        gptBinayak.transformer_blocks[b].mha.W_q.bias = assign(
            gptBinayak.transformer_blocks[b].mha.W_q.bias,q_b)
        gptBinayak.transformer_blocks[b].mha.W_k.bias = assign(
            gptBinayak.transformer_blocks[b].mha.W_k.bias,k_b.T)

        gptBinayak.transformer_blocks[b].mha.W_v.bias = assign(
            gptBinayak.transformer_blocks[b].mha.W_v.bias,v_b.T)


        gptBinayak.transformer_blocks[b].mha.out_proj.weight = assign(
            gptBinayak.transformer_blocks[b].mha.out_proj.weight,
            params["blocks"][b]["attn"]["c_proj"]["w"].T)

        gptBinayak.transformer_blocks[b].mha.out_proj.bias = assign(
            gptBinayak.transformer_blocks[b].mha.out_proj.bias,
            params["blocks"][b]["attn"]["c_proj"]["b"])


        gptBinayak.transformer_blocks[b].ff.layers[0].weight = assign(
            gptBinayak.transformer_blocks[b].ff.layers[0].weight,
            params["blocks"][b]["mlp"]["c_fc"]["w"].T
        )

        gptBinayak.transformer_blocks[b].ff.layers[0].bias = assign(
            gptBinayak.transformer_blocks[b].ff.layers[0].bias,
            params["blocks"][b]["mlp"]["c_fc"]["b"])

        
        gptBinayak.transformer_blocks[b].ff.layers[2].weight = assign(
            gptBinayak.transformer_blocks[b].ff.layers[2].weight,
            params["blocks"][b]["mlp"]["c_proj"]["w"].T
        )

        gptBinayak.transformer_blocks[b].ff.layers[2].bias = assign(
            gptBinayak.transformer_blocks[b].ff.layers[2].bias,
            params["blocks"][b]["mlp"]["c_proj"]["b"])


        gptBinayak.transformer_blocks[b].ln1.scale = assign(
            gptBinayak.transformer_blocks[b].ln1.scale,
            params["blocks"][b]["ln_1"]["g"]
        )

        gptBinayak.transformer_blocks[b].ln1.shift = assign(
            gptBinayak.transformer_blocks[b].ln1.shift,
            params["blocks"][b]["ln_1"]["b"]
        )

        gptBinayak.transformer_blocks[b].ln2.scale = assign(
            gptBinayak.transformer_blocks[b].ln2.scale,
            params["blocks"][b]["ln_2"]["g"]
        )

        gptBinayak.transformer_blocks[b].ln2.shift = assign(
            gptBinayak.transformer_blocks[b].ln2.shift,
            params["blocks"][b]["ln_2"]["b"]
        )

    gptBinayak.layer_norm.scale = assign(
        gptBinayak.layer_norm.scale,params["g"]
    )

    gptBinayak.layer_norm.shift = assign(
        gptBinayak.layer_norm.shift,params["b"])


    gptBinayak.out_head.weight = assign(
        gptBinayak.out_head.weight,params["wte"]) #weight typing used in gpt2 original


if __name__ == "__main__":
#load pretrained weights
    settings,params = download_and_load_gpt2(
        model_size="124M",models_dir="gpt2"
    )#idempotent command loads smol gpt 2 with weight tyed


    gptBinayak = llm.BinayakArchitecture()


    load_weights_into_binayak(gptBinayak,params)

    gptBinayak.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


            
    gptBinayak.to(device)

    torch.manual_seed(123)
    tokenizer = tiktoken.get_encoding("gpt2")
    token_ids = llm.generate_text(
        gptBinayak,
        idx = llm.token_to_ids(tokenizer,"You are a helpful ai assistant now answer the user's question \n What is the capital of france?").to(device),
    max_new_tokens = 20,
    context_size = llm.LLM_CONFIG["context_length"],
    top_k=20,
    temprature=1.2
    )

    print(f"Out from gpt: {llm.ids_to_tokens(tokenizer,token_ids)}")
    



    print("Sample training and val calculation on our dataset now")







    optimizer = torch.optim.AdamW(
    gptBinayak.parameters(),
    lr = 0.0004,weight_decay=0.1)

    num_epochs = 1

    train_loader,val_loader = llm_train.train_val_loader(max_length=256)
    train_losses,val_losses,tokens_seen = llm_train.train_model(
        gptBinayak,train_loader,val_loader,optimizer,device,
        num_epochs=num_epochs,eval_freq=5,eval_iter=5,
        start_context="Every effort moves you",tokenizer=tokenizer)
    




   


