import torch
from torch.utils.data import Dataset
import tiktoken
from supervised_finetune import prompt_formatter
from functools import partial
from torch.utils.data import DataLoader
import json



#allows each batch to have x padding
def batch_pad(batch,
              pad_token_id=50256,
              ignore_index=-100,
              allowed_max_length=None,
              device="cpu"):
    batch_max_length = max(len(item) + 1 for item in batch)

    inputs_lst,targets_lst = [],[]

    for item in batch:
        new_item = item.copy()
        new_item += [pad_token_id]

        padded = (
            new_item + [pad_token_id] * (batch_max_length - len(new_item)
        ))#padding to max length in batch


        inputs = torch.tensor(padded[:-1])
        targets = torch.tensor(padded[1:]) #+1 for target tensors

        mask = targets == pad_token_id #how many targets are padded?
        indices = torch.nonzero(mask).squeeze()

        if indices.numel() > 1:
            targets[indices[1:]] = ignore_index
            #replace all padded targets except 1 by -100 to remove their participation in loss

        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]



        inputs_lst.append(inputs)
        targets_lst.append(targets)

    inputs_tensor = torch.stack(inputs_lst).to(device)
    targets_tensor = torch.stack(targets_lst).to(device)
    return inputs_tensor,targets_tensor

def prepare_train_test_val_data(data,train_frac=0.85,
                                 test_frac=0.1,
                                 ):
    train_portion = int(len(data) *train_frac)
    test_portion = int(len(data) * test_frac)
    val_portion = len(data) - train_portion-test_portion

    train_data = data[:train_portion]
    test_data = data[train_portion:train_portion+test_portion]
    val_data = data[train_portion+test_portion:]


    return train_data,test_data,val_data


class InstructionDataset(Dataset):
    def __init__(self,data,tokenizer):
        self.data=data
        self.encoded_texts = []

        for entry in data:
            instruction_plus_input = prompt_formatter.format_alpaca(entry)
            response_text = prompt_formatter.format_alpaca_response(entry['output'])
            full_text = instruction_plus_input + response_text
            self.encoded_texts.append(
                tokenizer.encode(full_text)
            )

    def __getitem__(self,index):
        return self.encoded_texts[index]

    
    def __len__(self):
        return len(self.data)


    
num_workers = 0
batch_size = 8
torch.manual_seed(123)

tokenizer = tiktoken.get_encoding("gpt2")


with open("supervised_finetune/instruction-data.json","r",encoding="utf-8") as f:
    data = json.load(f)

train_data,test_data,val_data = prepare_train_test_val_data(data)

train_dataset = InstructionDataset(train_data,tokenizer)
test_dataset = InstructionDataset(test_data,tokenizer)
val_dataset = InstructionDataset(val_data,tokenizer)

train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            collate_fn=batch_pad,
            shuffle=True,
            drop_last=True,
            num_workers = num_workers,
    )

test_loaeder = DataLoader(
        test_dataset,
        batch_size=batch_size,
        collate_fn=batch_pad,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers
    )

val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        collate_fn = batch_pad,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers
    )

    

