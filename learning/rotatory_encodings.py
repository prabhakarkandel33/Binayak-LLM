import torch


device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 

def rope_params(head_dim,positions):

    #for each head this will return a sine and cosine table
    #sin(m(theta(posn)) sin...
    #theta = 10000**(-2i/d)
    #since we already skipped two in indices i.e(0,d,2) each 2 will automatically be selected
    #cos......

    #in a real head scenario this function will take in and return a sine and cosine across head dimension paritioned by 2
    #so for a context length of 1024 and 768 (so head) dimension this will return
    #1024*384 sine and 1024*384 cosine values
    assert head_dim % 2 == 0
    indices = torch.arange(0,head_dim,2,device=positions.device)
    inv_freq = 10000 ** (-indices.float()/head_dim)
   
    angles = positions.float()[:,None] *inv_freq[None,:]

    return angles.cos(),angles.sin()

def rope_split_half(x,cos,sin):
    first,second = x.float().chunk(2,dim=-1)
    return torch.cat((
        first*cos-second*sin,
        first*sin+second*cos
    ),dim=-1).to(device) #so pairs are put back in respective positions



positions = torch.tensor([2])
cos,sin = rope_params(8,positions)

q = torch.arange(1.,9.).reshape(1,1,1,8)#batch*no of head*no of tokens*head_dim
q_rot = rope_split_half(q,cos,sin)



#using a example with actual attention

torch.manual_seed(123)

q = torch.randn(1,2,4,8)
k = torch.randn(1,2,4,8)
v = torch.randn(1,2,4,8)

positions = torch.arange(4) #as per head_dim/2



cos,sin = rope_params(8,positions)

q_rot = rope_split_half(q,cos,sin)
k_rot = rope_split_half(k,cos,sin)
scores = q_rot @ k_rot.transpose(-2,-1)/k.shape[-1] ** 0.5

future_mask = positions[None,:] > positions[:,None]
masked_scores = scores.masked_fill(future_mask,-torch.inf)
weights = torch.softmax(masked_scores,dim=-1)
context = weights @ v

print(context)



