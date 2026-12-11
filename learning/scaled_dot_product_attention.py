import torch


sample_embeddings = torch.tensor([
            [1,2,3,1], #this
            [2,3,4,1], #is
            [4,2,2,5], #a
            [2,3,4,6], #embedding
]).to(torch.float32) #sample embedding vector dim = 4(as 4 entries) with vocab size of also 4


#first a sample calculation for 2nd vector we calculate context for that

vec = sample_embeddings[1]
d_in = sample_embeddings.shape[1]  #same shape as embedding dimensions
d_out = 2 #for example usually same as d_in


#initilializing learnable paramaters 

torch.manual_seed(42)
W_q = torch.nn.Parameter(torch.rand(d_in,d_out),requires_grad=False)
W_k = torch.nn.Parameter(torch.rand(d_in,d_out),requires_grad=False)
W_v = torch.nn.Parameter(torch.rand(d_in,d_out),requires_grad=False)


query = vec @ W_q #for a single processing stage query will be same for all embeddings since we are computing query for one with all network
key_2 = vec @ W_k #key for 2nd entry
value_2 = vec @ W_v # value for second entry


print(f"Single simple example choosing 2nd embedding, \n q:{query}, \n key:{key_2}, \n value:{value_2}\n\n")


#calculating for every embedding but still wrt to 2nd

keys = sample_embeddings @W_q
values = sample_embeddings @W_v


print(f"Complete k,v set for all embeddings wrt to 2 \n keys: {keys}, \n values: {values}\n\n")


#now calculating attention scores

#formula is q.k

key_2 = keys[1]
attn_score_22 = query.dot(key_2)

print(f"Solo attention score for emb2 wrt to 2: {attn_score_22}")


#attention score for all embeddings wrt to 2

attn_score_2 = query@keys.T

print(f"\n\n Complete attention score of all embeddings wrt to 2: \n {attn_score_2} \n\n")


#calculation attention weights simple just softmax(q.k(sqrt(dk))) to make sure numerical instability and variance is maintained

d_k = keys.shape[-1]
attn_weights_2 = torch.softmax(attn_score_2 / (d_k ** 0.5),dim=-1)

print(f"Complete attention weights for embedding 2: \n\n{attn_weights_2}")

#Finally a complete context vector for 2
context_vec_2 = attn_weights_2 @ values #finally weighted sum over values

print(f"\n\n Complete context vector: {context_vec_2}")

