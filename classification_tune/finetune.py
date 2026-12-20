import torch
import torch.nn as nn

from classification_tune.spam_data_loader import train_loader,test_loader,val_loader

from gpt_download import download_and_load_gpt2
import llm
from load_pretrained_gpt import load_weights_into_binayak
import tiktoken

settings,params = download_and_load_gpt2(
        model_size="124M",models_dir="gpt2"
)


classification_binayak = llm.BinayakArchitecture()

load_weights_into_binayak(classification_binayak,params)


classification_binayak.eval()
torch.manual_seed(123)
tokenizer = tiktoken.get_encoding("gpt2")


#freezing all weights
for param in classification_binayak.parameters():
    param.requires_grad=False


torch.manual_seed(123)

classification_binayak.out_head = nn.Linear(
        in_features=llm.LLM_CONFIG["embed_dim"],
        out_features=2 #our 2 spam no spam classes and 768 dim embeddings
)

#making the last three transformer block and the last layernorm also trainable
for param in classification_binayak.transformer_blocks[-1].parameters():
    param.requires_grad=True
for param in classification_binayak.transformer_blocks[-2].parameters():
    param.requires_grad=True
for param in classification_binayak.transformer_blocks[-2].parameters():
    param.requires_grad=True




for param in classification_binayak.layer_norm.parameters():
    param.requires_grad=True



def calc_accuracy_loader(data_loader,model,device,num_batches=None):
    model.eval()
    correct_predictions,num_examples=0,0


    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches,len(data_loader))


    for i,(input_batch,target_batch) in enumerate(data_loader):
        if i < num_batches:
            input_batch = input_batch.to(device)
            target_batch = target_batch.to(device)

            with torch.no_grad():
                logits = model(input_batch)[:,-1,:]

            predicted_labels = torch.argmax(logits,dim=-1)

            num_examples += predicted_labels.shape[0]
            correct_predictions += (
                    (predicted_labels == target_batch).sum().item()
            )
        else:
            break
    return correct_predictions/num_examples


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def calc_loss_batch(input_batch,target_batch,model,device):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)

    logits = model(input_batch)[:,-1,:]

    loss = torch.nn.functional.cross_entropy(logits,target_batch)
    return loss

def calc_loss_loader(data_loader,model,device,num_batches=None):
    total_loss = 0
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches,len(data_loader))


    for i,(input_batch,target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(
                    input_batch,target_batch,model,device)
            total_loss += loss.item()
        else:
            break

    return total_loss / num_batches


def evaluate_model(
        model,train_loader,val_loader,device,eval_iter):

    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(
                train_loader,
                model,
                device,
                num_batches=eval_iter
        )
        val_loss = calc_loss_loader(
                val_loader,
                model,
                device,
                num_batches=eval_iter
        )

    model.train()
    return train_loss,val_loss

def train_classifier(
        model,train_loader,val_loader,optimizer,device,
        num_epochs,eval_freq,eval_iter):
    train_losses,val_losses,train_accs,val_accs =[],[],[],[]

    examples_seen,global_step=0,-1

    for epoch in range(num_epochs):
        model.train()

        for input_batch,target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(
                    input_batch,
                    target_batch,
                    model,
                    device
            )
            loss.backward()
            optimizer.step()
            examples_seen += input_batch.shape[0]
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss,val_loss = evaluate_model(
                        model,train_loader,val_loader,device,eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)

                print(f"Ep {epoch+1} (Step {global_step:06d})\n Train Loss:{train_loss:.3f}\nVal loss:{val_loss:.3f}")

        train_accuracy = calc_accuracy_loader(
                train_loader,model,device,num_batches=eval_iter)
        val_accuracy = calc_accuracy_loader(
                val_loader,model,device,num_batches=eval_iter)


        print(f"Training accuracy {train_accuracy*100:.2f}")
        
        print(f"Val accuracy {val_accuracy*100:.2f}")

        train_accs.append(train_accuracy)
        val_accs.append(val_accuracy)


    return train_losses,val_losses,train_accs,val_accs,examples_seen

if __name__ == "__main__":            
    classification_binayak.to(device)

    optimizer = torch.optim.AdamW(classification_binayak.parameters(),lr=5e-5,weight_decay=0.1)
    train_losses,val_losses,train_accs,val_accs,examples_seen = train_classifier(
         classification_binayak,
        train_loader,
        val_loader,
        optimizer,
        device,
        num_epochs=10,
        eval_freq=50,
        eval_iter=5
    )





    train_accuracy = calc_accuracy_loader(train_loader,classification_binayak,device)

    val_accuracy = calc_accuracy_loader(val_loader,classification_binayak,device)



    test_accuracy = calc_accuracy_loader(test_loader,classification_binayak,device)


    print(f"Train accuracy: {train_accuracy*100}")
    print(f"Validation_accuracy: {val_accuracy*100}")
    print(f"Test accuracy: {test_accuracy*100}")




    torch.save(
        {
            "binayak_classifier":classification_binayak.state_dict(),
            "adam_state":optimizer.state_dict()
        },
        "finedtuned_classification_binayak_model.pth"
)

