

#testing uses already created causal attention class
#before running used set PYTHONPATH=.. to go to backward directory

import attn
import torch
import torch.nn as nn

class MultiHeadTest(nn.Module):

    def __init__(self,d_in,d_out,context_length,dropout,num_heads):
        super().__init__()
        self.heads = nn.ModuleList(
                    [attn.CausalAttention(d_in,d_out,context_length,dropout) 
                      for _ in range(num_heads)])

    def forward(self,x):
       return torch.cat([head(x) for head in self.heads],dim=-1)
"""
example = torch.normal(0,1,size=(3,3))
batch = torch.stack((example,example))

context_length = batch.shape[1]

d_in,d_out = 3,2


mha = MultiHeadTest(d_in,d_out,context_length,0.0,num_heads=2)

print(mha(batch).shape)
"""



#using batch matrix multiplication

#used gpt-2 parameters embed_size=768, attention heads=12, for now assume 100 token samples
sample_embed = torch.normal(0,1,size=(100,768))

batch = torch.stack((sample_embed,sample_embed))

batch_size,num_tokens,d_in = batch.shape

n_heads = 12
d_out = d_in

head_dim = d_out // n_heads #each projects to head_dim finally to aggregate to d_out (d_out % n_heads == 0(compulsory so projection can happen))

W_q = nn.Linear(d_in,d_out,bias=False)
W_k = nn.Linear(d_in,d_out,bias=False)
W_v = nn.Linear(d_in,d_out,bias=False)

queries = W_q(batch) #preserves to batch shape
keys = W_k(batch)
values = W_v(batch)

print(queries)


#intuition: always make the last rank the rank of intrest
#since for attention heads we are computing attention scores along each head
#it makes sense to project that as last order

queries = queries.view(batch_size,num_tokens,n_heads,head_dim) # changing dimensions so cross head multiplication can be batch handleed
values = values.view(batch_size,num_tokens,n_heads,head_dim) 

keys = keys.view(batch_size,num_tokens,n_heads,head_dim) 

#for transpose for each token at each head so (x,x,tok,head)
keys = keys.transpose(1,2) #(b,num_tokens,num_heads,head_dim) -> (b,num_heads,num_tokens,head_dim)
queries = queries.transpose(1,2) 
values = values.transpose(1,2)

attn_scores = queries @ keys.transpose(2,3) #same as q,k(t)

mask = torch.triu(torch.ones(num_tokens,num_tokens),diagonal=1)
mask_bool = mask.bool()[:num_tokens,:num_tokens] #mask as per no of tokens


attn_scores = attn_scores.masked_fill(
    mask_bool,-torch.inf)

attn_weights = torch.softmax(
    attn_scores/(keys.shape[-1]**0.5),dim=-1)

context_vec = (attn_weights @ values).transpose(1,2) #original (b,num_tokens,n_heads,head_dim)

context_vec = context_vec.contiguous().view(
    batch_size,num_tokens,d_out)
#need to reproject using contigious as transpose changed the strides and memory layout isn't same

#optional customary to include linear outside projection


context_vec = nn.Linear(d_out,d_out)(context_vec)

print(context_vec)
