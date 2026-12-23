import torch.nn as nn
import torch






class SelfAttention(nn.Module):


    def __init__(self,d_in,d_out,qkv_bias=False):
        
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.W_q = nn.Linear(d_in,d_out,bias=qkv_bias) 
        self.W_k = nn.Linear(d_in,d_out,bias=qkv_bias)
        self.W_v = nn.Linear(d_in,d_out,bias=qkv_bias)



    def forward(self,x):

        query = self.W_q(x)
        key = self.W_k(x)
        value = self.W_v(x) 


        attn_score = query @ key.T
        attn_weight = torch.softmax(attn_score / (key.shape[-1]**0.5),dim=-1)

        ctx = attn_weight @ value

        return ctx


class CausalAttention(SelfAttention):

    def __init__(self,d_in,d_out,context_length,dropout,qkv_bias=False):
        super().__init__(d_in,d_out,qkv_bias=qkv_bias)


        self.dropout = nn.Dropout(dropout)

        #masking and dropout
        self.register_buffer(
                "mask",
                torch.triu(torch.ones(context_length,context_length),diagonal=1),
        ) 

    def forward(self,x):

        b,num_tokens,d_in = x.shape
        query = self.W_q(x)
        key = self.W_k(x)
        value = self.W_v(x)


        attn_score = query @ key.transpose(1,2)
        attn_score = attn_score.masked_fill(
                self.mask.bool()[:num_tokens,:num_tokens],-torch.inf
        )

        attn_weights = torch.softmax(attn_score/(key.shape[-1]**0.5),dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        ctx = attn_weights @ value
        return ctx


class MultiHeadAttention(CausalAttention):
   

    def __init__(self,d_in,d_out,context_length,dropout,num_heads,qkv_bias=False):
        super().__init__(d_in,d_out,context_length,dropout,qkv_bias=qkv_bias)
        assert( d_out % num_heads == 0), "d must be divisible by num heads"

        self.num_heads = num_heads
        self.head_dim = d_out // num_heads #returns projection dimension to match output dimension
        self.out_proj = nn.Linear(d_out,d_out) #linear layer to combine outputs

    def rope_encoding(self,x,head_dim,positions):
    
        assert head_dim % 2 == 0
        
        indices = torch.arange(0,head_dim,2,device=positions.device)

        inv_freq = 10000 **(-indices.float()/head_dim)

        angles = positions.float()[:,None] * inv_freq[None,:]

          
        first,second = x.float().chunk(2,dim=-1)

        return torch.cat((
            first*angles.cos() - second*angles.sin(),
            first*angles.sin() + second*angles.cos()
        ),
            dim=-1
        )

    def forward(self,x):
        b,num_tokens,d_in = x.shape
        keys = self.W_k(x)
        queries = self.W_q(x)
        values = self.W_v(x)

        keys = keys.view(b,num_tokens,self.num_heads,self.head_dim) #unrolling the last dimension
        values = values.view(b,num_tokens,self.num_heads,self.head_dim)

        queries = queries.view(b,num_tokens,self.num_heads,self.head_dim)

        keys = keys.transpose(1,2) #(b,num_tokens,num_head,head_dim) -> (b,num_head,num_tokens,head_dim)
        queries = queries.transpose(1,2)
        values = values.transpose(1,2)

        #positions_calculations

        positions = torch.arange(num_tokens,device=x.device)
        queries = self.rope_encoding(queries,self.head_dim,positions)
        keys = self.rope_encoding(keys,self.head_dim,positions)

        attn_scores = queries @ keys.transpose(2,3) #dot product for each head
        mask_bool = self.mask.bool()[:num_tokens,:num_tokens]

        attn_scores.masked_fill_(mask_bool,-torch.inf)

        attn_weights = torch.softmax(
            attn_scores/ keys.shape[-1]**0.5,dim=-1)

        attn_weights= self.dropout(attn_weights)

        context_vec = (attn_weights @ values).transpose(1,2)

        context_vec = context_vec.contiguous().view(
            b,num_tokens,self.d_out
        )#re projecting the output from all attention heads


        context_vec = self.out_proj(context_vec) #outward projection strictly not necessary but common
        return context_vec

    



if __name__ == "__main__":

    torch.manual_seed(123)

    inputs = torch.normal(0,1,size=(6,3))
    batch = torch.stack((inputs,inputs),dim=0)

    batch_size,context_length,d_in = batch.shape
    attn = MultiHeadAttention(d_in,d_out=4,context_length=context_length,dropout=0.0,num_heads=2)
    print(attn(batch))
