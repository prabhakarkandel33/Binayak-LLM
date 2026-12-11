import torch.nn as nn
import torch


class SelfAttention(nn.Module):


    def __init__(self,d_in,d_out):
        
        super().__init__()
        self.W_q = nn.Linear(d_in,d_out,bias=False) 
        self.W_k = nn.Linear(d_in,d_out,bias=False)
        self.W_v = nn.Linear(d_in,d_out,bias=False)



    def forward(self,x):

        query = self.W_q(x)
        key = self.W_k(x)
        value = self.W_v(x) 


        attn_score = query @ key
        attn_weight = torch.softmax(attn_score / (key.shape[-1]**0.5),dim=-1)

        ctx = attn_weight @ value

        return ctx



#masking allows us to make sure future tokens don't have influence

sa = SelfAttention(d_in=5,d_out=5)
inputs = torch.normal(0,1,size=(5,5))

queries = sa.W_q(inputs)
keys = sa.W_k(inputs)
values = sa.W_v(inputs)

attn_scores = queries @ keys

attn_weights = torch.softmax(attn_scores/(keys.shape[-1]**0.5),dim=-1)

#now we mask using torch's tril function
context_length = attn_scores.shape[0]
mask_simple = torch.tril(torch.ones(context_length,context_length))
masked_simple = attn_weights * mask_simple

#normalizing after the mask
mask_sum = masked_simple.sum(dim=-1,keepdim=True)
masked_simple /= mask_sum
print(f"Simple masked attention weights: \n{masked_simple}")



#more clever mask allowing for softmax normalization

sa = SelfAttention(d_in=5,d_out=5)
inputs = torch.normal(0,1,size=(5,5))

queries = sa.W_q(inputs)
keys = sa.W_k(inputs)
values = sa.W_v(inputs)

attn_scores = queries @ keys

mask = torch.triu(torch.ones(context_length,context_length),diagonal=1)
masked = attn_scores.masked_fill(mask.bool(),-torch.inf)


attn_weights = torch.softmax(masked/(keys.shape[-1] ** 0.5),dim=-1)


#dropout also applied

dropout = nn.Dropout(0.5)
attn_weights = dropout(attn_weights)
print(attn_weights)
