import torch



sample_embeddings = torch.tensor([
            [1,2,3,1], #this
            [2,3,4,1], #is
            [4,2,2,5], #a
            [2,3,4,6], #embedding
]).to(torch.float32) #sample embedding vector dim = 4(as 4 entries) with vocab size of also 4


#example implementation of self attention for 2nd query i.e [is] -> [2,3,4,1]
query = sample_embeddings[1]

#compute attention scores with respect to every other embedding by dot product of query with every vec 
#attention_score[2] = [dot(2,1),dot[2,2],dot[2,3]....]

attention_score_2 = torch.zeros(query.shape) #since we calculate attention weights for only 2
for i,vec in enumerate(sample_embeddings):
    attention_score_2[i] = torch.dot(query,vec)


#normalize attention score to get attention weights
attention_weight_2 = torch.softmax(attention_score_2,dim=-1)

#now apply that attention weight to each vector by weighted sum to receive context vector

context_vec = torch.zeros(query.shape)

for i,vec in enumerate(sample_embeddings):
    context_vec += attention_weight_2[i]*vec

print(f"Single query example with query2 the context vector was: {context_vec} \n")



#Now implementation for every query so every embedding assumes a query role at a time for calculating attention scores


attention_scores = torch.zeros(sample_embeddings.shape) #complete n*n weight matrix
for i,query in enumerate(sample_embeddings):
    for j,ip in enumerate(sample_embeddings):
       attention_scores[i,j] = torch.dot(query,ip)

attention_weights = torch.softmax(attention_scores,dim=-1)

#no aggregated context vector also
context_vec = torch.zeros(sample_embeddings.shape)
for i in range(len(sample_embeddings)):
    for j in range(len(sample_embeddings)):
        context_vec[i] += attention_weights[i,j] * sample_embeddings[j] #so create a context row populating the weighted attention from inputj to current context for every one including own



print(f"Final complete context vector: {context_vec}\n")


#complete each pytorch headacheless approach ;)

attention_scores = sample_embeddings@sample_embeddings.T
attention_weights = torch.softmax(attention_scores,dim=-1)
context_vec = attention_weights@sample_embeddings

print(f"Concisely: {context_vec}\n")


