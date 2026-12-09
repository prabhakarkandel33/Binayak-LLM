import re



with open("dict.txt","r",encoding="utf-8") as f:
    raw_text = f.read()


#creation of vocabulary

preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)',raw_text) # splitting by puncutations and other stoppers very naive 

preprocessed = [item.strip() for item in preprocessed if item.strip()] #removing spaces


preprocessed = sorted(set(preprocessed))
preprocessed.extend(["<|endoftext|>","<|unk|>"])


vocab = {token:integer for integer,token in enumerate(preprocessed)}



class BasicTokenizer:

    def __init__(self,vocab):
        self.token_to_int = vocab
        self.int_to_token = {integer:token for token,integer in vocab.items()}


    def encode(self,text):
        #mirrors creation of vocabulary

        preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)',text)

        preprocessed = [item.strip() for item in preprocessed if item.strip()]

        preprocessed = [item if item in self.token_to_int else '<|unk|>' for item in preprocessed]


        ids = [self.token_to_int[s] for s in preprocessed]

        return ids


    def decode(self,ids):
        text = " ".join([self.int_to_token[i] for i in ids])
        text = re.sub(r'\s+([,.?!"()\'])', r'\1', text)

        return text



if __name__ == "__main__":
    tokenizer = BasicTokenizer(vocab)
    text = "My name is prabhakar "
    text2 = "This is a test of basic tokenizer"

    final_text = " <|endoftext|> ".join((text,text2)) #endof text used for appending
    ids = tokenizer.encode(final_text)
    print(ids)
    print(tokenizer.decode(ids))




