import torch.nn as nn
import torch

import attn

import tiktoken

#GPT2 Parameters
LLM_CONFIG={
        "n_embeddings" : 50257,
        "context_length" : 1024, 
        "embed_dim" : 768,
        "num_transformer_layers" : 12,
        "num_attention_heads" : 12,
        "dropout_rate"  : 0.1,
        "qkv_bias":True

}



class BinayakArchitecture(nn.Module):

    def __init__(self,LLM_CONFIG=LLM_CONFIG):

        super().__init__()

        self.token_embedding = nn.Embedding(LLM_CONFIG["n_embeddings"],LLM_CONFIG["embed_dim"])
        self.positional_embedding = nn.Embedding(LLM_CONFIG["context_length"],LLM_CONFIG["embed_dim"]) 
        
        self.LLM_CONFIG=LLM_CONFIG


        self.transformer_blocks = nn.Sequential(
            *[Transformer(LLM_CONFIG["embed_dim"],LLM_CONFIG["dropout_rate"],LLM_CONFIG["context_length"],LLM_CONFIG["num_attention_heads"],LLM_CONFIG["qkv_bias"]) for _ in range(LLM_CONFIG["num_transformer_layers"])]
        )
        self.layer_norm = LayerNorm(LLM_CONFIG["embed_dim"])

        self.out_head = nn.Linear(
            LLM_CONFIG["embed_dim"],LLM_CONFIG["n_embeddings"],bias=False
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


    def summary(self):
        print("\n\nBinayak LLM parameters\n\n")
        print(f"Total params: {self.num_params()}")

        transformer_weights = sum(p.numel() for p in self.transformer_blocks.parameters())

        print(f"Total number of weights of one transfomer block: {int(transformer_weights/self.LLM_CONFIG["num_transformer_layers"])}")

        print(f"Total number of weights in final layer norm: {sum(p.numel() for p in self.layer_norm.parameters())}")

        mha_weight = sum(p.numel() for p in self.transformer_blocks[0].mha.parameters())

        print(f"Total no of weights in single multihead attention instance: {mha_weight}")


        single_head_weight = int(mha_weight/self.LLM_CONFIG["num_attention_heads"])

        print(f"Total no of weights in a single attention head: {single_head_weight}")
        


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

    def __init__(self,embed_dim):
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
    def __init__(self,embed_dim,dropout_rate,context_length,num_attention_heads,qkv_bias=False):
        super().__init__()

        self.ln1 = LayerNorm(embed_dim)
        self.mha = attn.MultiHeadAttention(
            d_in=embed_dim,
            d_out=embed_dim,
            context_length=context_length,
            dropout = dropout_rate,
            num_heads= num_attention_heads,
            qkv_bias=qkv_bias
        )
        self.ff = FeedForward(embed_dim)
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



def generate_text(model,idx,max_new_tokens,context_size,temprature=0.0,top_k=None,eos_id=None):

    #idx is (batch,n_tokens) array of indices in current context
    for _ in range(max_new_tokens):
        idx_cond = idx[:,-context_size:] #cropping to context size

        with torch.no_grad():
            logits = model(idx_cond)



        logits = logits[:, -1, :] #extract last vector

        if top_k is not None:
            top_logits, _ = torch.topk(logits,top_k)
            min_val = top_logits[:,-1] #minimum val of top k i.e lowest among th higher
            logits = torch.where(
                    logits < min_val,
                    torch.tensor(float('-inf')).to(logits.device),
                    logits
            ) #replace non topk values by -inf so softmax will normalize them to have 0 probability

        if temprature > 0.0:
            logits = logits/temprature
            probs = torch.softmax(logits,dim=-1)
            idx_next = torch.multinomial(probs,num_samples=1) #non deterministic probabilstic sampling
        else:
            idx_next = torch.argmax(logits,dim=-1,keepdim=True)


        if idx_next == eos_id:
            break #break if next token is <endoftext> or border token
            

        # extract the largest prob token id
        # torch.argmax will always return index of the largest value since our last logit will be of size 1*len_vocab
        # the argmax value will the index i.e entry representing id of tokens that was predicted since it was softmax it will be normalized so that most probable token id is extracted we can simply index that id for lookup for next token
        
        #torch.multinomal will sample as per distribution slightly non deterministic this coupled with top-k mask as well as temprature scaling will produce different outputs
        idx = torch.cat((idx,idx_next),dim=1) #append the current logit

    return idx


def token_to_ids(tokenizer,token):
    encoded = tokenizer.encode(token)
    return torch.tensor(encoded).unsqueeze(0) #adding a dimension


def ids_to_tokens(tokenizer,ids):
    flattened = ids.squeeze(0).tolist() #flatten the dimension to arrive at proper logit
    return tokenizer.decode(flattened) #decode the ids back




if __name__ == "__main__":
    tokenizer = tiktoken.get_encoding("gpt2")
    
    start = "hello there"

    model = BinayakArchitecture()

    model.summary()

        
    model.eval() # dropout since we did inference


    out = generate_text(
        model=model,
        idx=token_to_ids(tokenizer,start),
        max_new_tokens=6,
        context_size=LLM_CONFIG["context_length"])


    print(ids_to_tokens(tokenizer,out))

   

