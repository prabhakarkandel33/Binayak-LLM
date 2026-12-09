import tiktoken
from data_loader import *

tokenizer = tiktoken.get_encoding("gpt2")

vocab_size = tokenizer.n_vocab #5027

output_dim = 256 #creates 256 representation for each vocab (5027 * 256)

torch.manual_seed(123)

token_embedding_layer = torch.nn.Embedding(vocab_size,output_dim)


context_length = 4
pos_embedding_layer = torch.nn.Embedding(context_length,output_dim)
pos_embeddings = pos_embedding_layer(torch.arange(context_length)) #absolute learnable positional embeddings


if __name__ == "__main__":
    max_length = 4

    with open("dict.txt","r",encoding="utf-8") as f:
        raw_text = f.read()

    dataloader = create_dataloader(
    raw_text,batch_size=8,max_length=max_length,
    stride=max_length,shuffle=False)

    data_iter = iter(dataloader)
    inputs,targets = next(data_iter)
    
    token_embeddings = token_embedding_layer(inputs)

    input_embeddings = token_embeddings + pos_embeddings

    print(input_embeddings.shape)
