#text generation loss simplified
#uses precreated classes
#run with SETPYTHONPATH=.. since previous directory was used
import torch
import tiktoken
import llm


"""
Assume we want our llm to learn:

God is the greatest and honourable
I really like movies and chips


so inherently assume we are in 3rd stage of context
window where our goal is to predict like this


God is the(i/p) -> savior life (o/p)
I really like(i/p) -> movies chips(o/p)

so we create token id mapping that is unique lookup
keep in mind this is just a scalar simply a id
a reverse lookup table

where


so our input and output mapping is like:

[id(God),id(is),id(the)] -> [id(savior),...]

so we segment thse as tensors


"""

#these are all dummy ids

tokenizer = tiktoken.get_encoding("gpt2")




#these are the decoded ids i got

"""
[13482, 318, 262]
[82, 15759, 1204]
[40, 1107, 588]
[76, 20526, 11594]


"""

inputs = torch.tensor([
    [13482, 318, 262], #god is the
    [40, 1107, 588],#i really like
])


targets = torch.tensor([
        [82, 15759, 1204], #savior life(targets of inputs1)
        [76, 20526, 11594] #target of inputs2
])


model = llm.BinayakArchitecture()

with torch.no_grad():
    logits = model(inputs)

print(f"\n\nInput tensors: \n{inputs} \n\nOutput Targets: \n{targets}")
print(f"\n\nOutput logits from model: \n {logits}")


probas = torch.softmax(logits,dim=-1)
token_ids = torch.argmax(probas,dim=-1,keepdims=True)

print(f"\n\nPredicted token ids: \n{token_ids}")
print(token_ids.shape)

print(f"\n\nAfter running decoding:\n Target: {llm.ids_to_tokens(tokenizer,targets[0])} \n Model Output: {llm.ids_to_tokens(tokenizer,token_ids[0].flatten())}")


text_idx = 0
context_len = 10

output_prob_1 = probas[0,[0,1,2],targets[0]]
output_prob_2 = probas[1,[0,1,2],targets[1]] #again for 1st example all probable outputs the model took

output_prob = torch.cat((output_prob_1,output_prob_2))
log_prob = torch.log(output_prob)
avg_log_likelihood = torch.mean(log_prob)
cross_entropy_loss = -avg_log_likelihood
print(f"Cross entropy loss is calculated raw: {cross_entropy_loss}")
#here dimensionality of probas are
#exampleno*tokens*vocab dim


#so we extract for 1st example all the tokens that will follow it so 3 prediction tokens, and we select the appropriate id index since the target will mirror the exact probabiltiy so since target is x we expect in case of proper training that entry to be close to 1 meaning that our model correctly predicted that it were one taking log of it will give us exactly that since log(x) will approach 0 as x tends to 1 we aim to minimize it and since due to probability our x will be like 0.xx so log(x) < 0 so eventually we will take negative of that average value this is what we call cross entropy loss



#using cross entropy or average negative log likelihood
#compact torch implementation 
logits_flat = logits.flatten(0,1)
targets_flat = targets.flatten()

loss = torch.nn.functional.cross_entropy(logits_flat,targets_flat)
#this will handle softmaxing the logits
#indexing the subsequent token ids
#avg(log(model(op))) and negative 

print(f"\n\nCross entropy loss:{loss}")
