import data_loader
import llm
import torch
import tiktoken


def train_val_loader(fname="dict.txt",train_size=0.9,max_length=llm.LLM_CONFIG["context_length"]):
    with open(fname,"r",encoding="utf-8") as f:
        raw_txt = f.read()

    train_ratio = int(len(raw_txt) * train_size)
    train_data = raw_txt[:train_ratio]
    val_data = raw_txt[train_ratio:]
    
    train_loader = data_loader.create_dataloader(
        train_data,
        batch_size=2,
        max_length=max_length,
        stride = max_length,
        shuffle=True,
        num_workers=0
    )

    val_loader = data_loader.create_dataloader(
       val_data,
       batch_size=2,
       max_length=max_length,
       shuffle=False,
       num_workers=0
    )

    return train_loader,val_loader


def calc_loss_batch(input_batch,target_batch,model,device):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)

    logits = model(input_batch)
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0,1),target_batch.flatten()
    )
    return loss



def calc_loss_loader(data_loader,model,device,num_batches=None):
    total_loss = 0
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader) #iterate over all if no num batches specified
    else:
        num_batches = min(num_batches,len(data_loader))
        #cap num batches to length of dataloader



    for i,(input_batch,target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(
                input_batch,target_batch,model,device)

            total_loss += loss.item()

        else:
            break

    return total_loss / num_batches



def evaluate_model(model,train_loader,val_loader,device,eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(
            train_loader,model,device,num_batches=eval_iter)

        val_loss = calc_loss_loader(
            val_loader,model,device,num_batches=eval_iter
        )

    model.train()
    return train_loss,val_loss


def generate_and_print_sample(model,tokenizer,device,start_context):
    model.eval()
    context_size = model.positional_embedding.weight.shape[0]
    encoded = llm.token_to_ids(tokenizer,start_context).to(device)

    with torch.no_grad():
        token_ids = llm.generate_text(
            model=model,
            idx=encoded,
            max_new_tokens=50,
            context_size=context_size
            )

    decoded_text = llm.ids_to_tokens(tokenizer,token_ids)

    print(decoded_text.replace("\n"," "))
    model.train()


def train_model(model,train_loader,val_loader,
                optimizer,device,num_epochs,
                eval_freq,eval_iter,start_context,
                tokenizer):
    train_losses,val_losses,track_tokens_seen = [],[],[]

    tokens_seen,global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()
        for input_batch,target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(
                input_batch,target_batch,model,device
            )
            loss.backward()
            optimizer.step()
            tokens_seen += input_batch.numel()
            global_step += 1
            

            if global_step % eval_freq == 0:
                train_loss,val_loss = evaluate_model(
                    model,train_loader,val_loader,device,eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)

                track_tokens_seen.append(tokens_seen)

                print(f"Ep {epoch+1} (Step {global_step:06d}) \n Train loss:{train_loss:.3f}, val loss: {val_loss:.3f}")
        generate_and_print_sample(
            model,tokenizer,device,start_context)

    return train_losses,val_losses,track_tokens_seen



if __name__ == "__main__":
    
    train_loader,val_loader = train_val_loader(max_length=256)

    
    torch.manual_seed(123)
    model = llm.BinayakArchitecture()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr = 0.0004,weight_decay=0.1
    )

    num_epochs = 1

    tokenizer = tiktoken.get_encoding("gpt2")
    train_losses,val_losses,tokens_seen = train_model(
        model,train_loader,val_loader,optimizer,device,
        num_epochs=num_epochs,eval_freq=5,eval_iter=5,
        start_context="Every effort moves you",tokenizer=tokenizer)
    
    choice = input("Save model state y/n?")

    if choice == "y":

        torch.save(
            {"model_state_dict":model.state_dict(),
            "optimizer_state_dict":optimizer.state_dict()
             },
            "model_state.pth"
    )#saving the model

        print("Model state saved at: model_state.pth")
