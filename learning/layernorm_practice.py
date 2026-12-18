#user set pythonpath=.. to use that import for using layernorm class
#or run from ../ with uv run learning.

import torch
import llm



input = torch.randn(5,6)


#run it through a sample network

network = torch.nn.Sequential(torch.nn.Linear(6,4),torch.nn.ReLU())
input = network(input)


print("\n\nInput tensor:\n\n")
print(input)



#-1 aggregates for row
pre_norm_mean = torch.mean(input,dim=-1,keepdims=True) #mean for row
pre_norm_variance = torch.var(input,dim=-1,keepdims=True)


print(f"\nPrenorm stats:\nVariance: {pre_norm_variance} \n Mean: {pre_norm_mean}")


input = (input - pre_norm_mean) / torch.sqrt(pre_norm_variance)


post_norm_mean = torch.mean(input,dim=-1,keepdims=True)
post_norm_variance = torch.var(input,dim=-1,keepdims=True)

print(f"\n\nPost Norm stats: \n Mean:{post_norm_mean} \n Variance: {post_norm_variance}")



#using our coded layernorm class

ln = llm.LayerNorm(embed_dim=5)


op = ln(torch.rand(6,5))


post_norm_mean = torch.mean(op,dim=-1,keepdims=True)
post_norm_variance = torch.var(op,dim=-1,keepdims=True,unbiased=False)




print(f"\n\nPost Norm stats prebuilt class: \n Mean:{post_norm_mean} \n Variance: {post_norm_variance}")
