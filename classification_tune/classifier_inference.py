import torch
import llm
from classification_tune import finetune
from classification_tune.spam_data_loader import test_loader,train_dataset
import tiktoken

tokenizer = tiktoken.get_encoding("gpt2")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
classifier_binayak = finetune.classification_binayak

def classify_review(
        text,model,tokenizer,device,max_length=None,
        pad_token_id=50256):


    model.eval()

    input_ids = tokenizer.encode(text)
    supported_context_length = model.positional_embedding.weight.shape[1]

    input_ids = input_ids[:min(max_length,supported_context_length)]#truncate to either llm context size or max length

    input_ids += [pad_token_id] * (max_length - len(input_ids))

    input_tensor = torch.tensor(
            input_ids,device=device
    ).unsqueeze(0)

    with torch.no_grad():
        logits = model(input_tensor)[:,-1,:]
    

    predicted_label = torch.argmax(logits,dim=-1).item()
    #since the out head has two neurons this will correspond to 1 i.e 1st index if 1st got fired(spam)

    return "spam" if predicted_label == 1 else "not spam"



pretrained_classifier = torch.load("finedtuned_classification_binayak_model.pth",map_location=device)
classifier_binayak.load_state_dict(pretrained_classifier["binayak_classifier"])


optimizer = torch.optim.AdamW(classifier_binayak.parameters(),lr=5e-5,weight_decay=0.1)
optimizer.load_state_dict(pretrained_classifier["adam_state"])

classifier_binayak.to(device)

test_accuracy = finetune.calc_accuracy_loader(test_loader,classifier_binayak,device)


while True:
    user_prompt = input("Enter a sample text to check if spam --->> ")

    print(classify_review(user_prompt,classifier_binayak,tokenizer,device,max_length=train_dataset.max_length))



