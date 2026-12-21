from supervised_finetune.prepare_instruct_dataset import *
from llm_train import calc_loss_loader,train_model
from gpt_download import download_and_load_gpt2
from load_pretrained_gpt import load_weights_into_binayak 
from llm import BinayakArchitecture,generate_text,token_to_ids,ids_to_tokens
import torch
from supervised_finetune.prompt_formatter import format_alpaca,format_alpaca_response 

settings,params = download_and_load_gpt2(
    model_size="355M",
    models_dir="gpt2"
)

LLM_CONFIG_MEDIUM={
        "n_embeddings" : 50257,
        "context_length" : 1024, 
        "embed_dim" : 1024,
        "num_transformer_layers" : 24,
        "num_attention_heads" : 16,
        "dropout_rate"  : 0.1,
        "qkv_bias":True

}

def test_set_evaluation(test_data,model,tokenizer,device):
    torch.manual_seed(123)
    for entry in test_data:
        input_text= format_alpaca_response(entry)
        token_ids = generate_text(
                model=model,
                idx=token_to_ids(tokenizer,input_text).to(device),
                max_new_tokens=256,
                context_size=LLM_CONFIG_MEDIUM["context_length"],
                eos_id=50256
        )

        llm_response = ids_to_tokens(tokenizer,token_ids)

        response_text = (
                llm_response[len(input_text):]
                .replace("### Response:","").strip()
        )

        print(input_text)

        print(f"\n\nCorrect Response: {entry['output']}")
        print(f"\n\nModel Response: {response_text.strip()}")
        print("-"*10)

         




instruct_binayak = BinayakArchitecture(LLM_CONFIG_MEDIUM)
load_weights_into_binayak(instruct_binayak,params)


torch.manual_seed(123)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = tiktoken.get_encoding("gpt2")
optimizer = torch.optim.AdamW(
    instruct_binayak.parameters(),
    lr=0.00005,
    weight_decay=0.1
)
num_epochs=2

train_losses,val_losses,tokens_seen = train_model(
    instruct_binayak,train_loader,val_loader,optimizer,device,num_epochs=num_epochs,eval_freq=5,eval_iter=5,
    start_context=format_alpaca(val_data[0]),
    tokenizer=tokenizer
)


torch.save(
    {"instruct_binayak_state":instruct_binayak.state_dict(),
     "adam_state":optimizer.state_dict()
    },
    "instruct_binayak.pth"
)


test_set_evaluation(
    test_data,
    instruct_binayak,
    tokenizer,
    device
)


