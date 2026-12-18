#print loading model sample
#loading model, performing inference or even training for one more epoch


import torch
import llm
import llm_train
import tiktoken
import data_loader

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = tiktoken.get_encoding("gpt2")

checkpoint = torch.load("model_state.pth",map_location=device)


model = llm.BinayakArchitecture()

model.load_state_dict(checkpoint["model_state_dict"])

optimizer = torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=0.1)

optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

model.to(device)
#performing inference on loaded model

llm_train.generate_and_print_sample(model,tokenizer,device,start_context="Every body is,")
   
torch.manual_seed(123)
 
num_epochs = 1

print("Retraining after save")

train_loader,val_loader = llm_train.train_val_loader(max_length=256)

train_losses,val_losses,tokens_seen = llm_train.train_model(
        model,train_loader,val_loader,optimizer,device,
        num_epochs=num_epochs,eval_freq=5,eval_iter=5,
        start_context="Every effort moves you",tokenizer=tokenizer)



