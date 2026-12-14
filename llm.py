import torch.nn as nn
import torch

import attn

import tiktoken

#GPT2 Parameters
n_embeddings = 50257
context_length = 1024
embed_dim = 768
num_transformer_layers = 12
num_attention_heads = 12
dropout_rate  = 0.1



class BinayakArchitecture(nn.Module):

    def __init__(self):

        super().__init__()

        self.token_embedding = nn.Embedding(n_embeddings,embed_dim)
        self.positional_embedding = nn.Embedding(context_length,embed_dim) 
        


        self.transformer_blocks = nn.Sequential(
            *[Transformer() for _ in range(num_transformer_layers)]
        )
        self.layer_norm = LayerNorm(embed_dim)

        self.out_head = nn.Linear(
            embed_dim,n_embeddings,bias=False
        )

    def forward(self,in_idx):
        batch_size,seq_len = in_idx.shape
        tok_embeds = self.token_embedding(in_idx)
        pos_embeds = self.positional_embedding(torch.arange(
                seq_len,device=in_idx.device
        ))

        x = tok_embeds + pos_embeds

        x = self.transformer_blocks(x)

        x = self.layer_norm(x)

        logits = self.out_head(x)

        return logits


    def num_params(self):
        total_params = sum(p.numel() for p in self.parameters())
        return total_params


class LayerNorm(nn.Module):
    def __init__(self,embed_dim):
        super().__init__()

        self.eps = 1e-5 #small value to avoid DIV by 0

        self.scale = nn.Parameter(torch.ones(embed_dim))
        self.shift = nn.Parameter(torch.zeros(embed_dim))

    def forward(self,x):
        mean = x.mean(dim=-1,keepdim=True) #mean and variance across row and column

        var = x.var(dim=-1,keepdim=True,unbiased=False)

        #unbiased=False used for population i.e large batch no bassel's correction i.e divide by N not N-1


        norm_x = (x - mean) / torch.sqrt(var + self.eps) #unit variance and 0 mean for stability

        return self.scale * norm_x + self.shift #two learnable parameters added


#GELU activation

class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self,x):

        return 0.5 * x*(1+torch.tanh(torch.sqrt(torch.tensor(2.0/torch.pi)) * ( x+0.044715 * torch.pow(x,3))))



class FeedForward(nn.Module):

    def __init__(self):
        super().__init__()

        #first project embed space to 4 times apply gelu then reproject in same so to learn representation
        self.layers = nn.Sequential(
            nn.Linear(embed_dim,4*embed_dim),
            GELU(),
            nn.Linear(4*embed_dim,embed_dim)
        )

    def forward(self,x):
        return self.layers(x)


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()

        self.ln1 = LayerNorm(embed_dim)
        self.mha = attn.MultiHeadAttention(
            d_in=embed_dim,
            d_out=embed_dim,
            context_length=context_length,
            dropout = dropout_rate,
            num_heads= num_attention_heads
        )
        self.ff = FeedForward()
        self.ln2 = LayerNorm(embed_dim)
        self.drop_residual = nn.Dropout(dropout_rate)

        

    def forward(self,x):

        res = x
        x = self.ln1(x)
        x = self.mha(x)
        x = self.drop_residual(x)
        x = x + res

        res = x
        x = self.ln2(x)
        x = self.ff(x)
        x = self.drop_residual(x)
        x = x + res

        return x



def generate_text(model,idx,max_new_tokens,context_size):

    #idx is (batch,n_tokens) array of indices in current context
    for _ in range(max_new_tokens):
        idx_cond = idx[:,-context_size:] #cropping to context size

        with torch.no_grad():
            logits = model(idx_cond)



        logits = logits[:, -1, :] #extract last vector
        probs = torch.softmax(logits,dim=-1) # of shape (batch,vocab_size)

        idx_next = torch.argmax(probs,dim=-1,keepdim=True) # extract the largest prob token

        idx = torch.cat((idx,idx_next),dim=1) #append the current logit

    return idx



if __name__ == "__main__":
    tokenizer = tiktoken.get_encoding("gpt2")
    
    start = "hello there"
    encoded = tokenizer.encode(start)

    encoded_tensor = torch.tensor(encoded).unsqueeze(0) #adds  a batch dimension to pass to network

    model = BinayakArchitecture()
    model.eval() # dropout since we did inference


    out = generate_text(
        model=model,
        idx=encoded_tensor,
        max_new_tokens=6,
        context_size=context_length)

   
    decoded_text = tokenizer.decode(out.squeeze(0).tolist())

    print(decoded_text)
