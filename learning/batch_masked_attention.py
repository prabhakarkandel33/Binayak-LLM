import torch
import torch.nn as nn



sample_embed = torch.tensor(
                [[2,3,4,5],
                [2,2,1,3],
                [1,4,1,2]]).to(torch.float32)

#so for 3 tokens and embed_dim of 4 3*4

#stack up for multi batch training

batch = torch.stack((sample_embed,sample_embed*2)) #creates new dimension with new batch

print(batch.shape)
print(f"\nBatch:\n{batch}\n\n")

#so batch is 2*3*4(batch_size*num_tokens*embed_dim))


batch_size,num_tokens,embed_dim = batch.shape

d_in = embed_dim #embed dim and d_in match
d_out = d_in

w_q_linear = nn.Linear(d_in,d_out,bias=False)
queries = w_q_linear(batch)

w_k_linear = nn.Linear(d_in,d_out,bias=False)
keys = w_k_linear(batch)

w_v_linear = nn.Linear(d_in,d_out,bias=False)
values = w_v_linear(batch)

W_q = torch.nn.Parameter(torch.rand(d_in,d_out),requires_grad=False)
W_k = torch.nn.Parameter(torch.rand(d_in,d_out),requires_grad=False)
W_v = torch.nn.Parameter(torch.rand(d_in,d_out),requires_grad=False)

#copying over the better initializations offered by nn.Linear(Raschka's exercise)
W_q = torch.nn.Parameter(w_q_linear.weight.T)
W_v = torch.nn.Parameter(w_v_linear.weight.T)
W_k = torch.nn.Parameter(w_k_linear.weight.T)

#custom silly experiment to understand vector orientation
#the projections queries_1 and queries by nn.Linear and nn.Parameter must agree

queries_1 = batch @ W_q
values_1 = batch @ W_v
keys_1 = batch@ W_k




#print(f"\n{queries}\n{queries_1}")

attn_scores = queries_1 @ keys_1.transpose(1,2)

mask = torch.triu(torch.ones(attn_scores.shape),diagonal=1)

attn_scores.masked_fill_(mask.bool(),-torch.inf)

attention_weights = torch.softmax((attn_scores/(keys_1.shape[-1] ** 0.5)),dim=-1)

context_vec = attention_weights @ values_1




print(context_vec.shape)
print(batch.shape)
print(f"Final context vector:\n\n{context_vec}")
