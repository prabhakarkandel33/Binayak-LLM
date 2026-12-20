import pandas as pd
from pathlib import Path


data_file_path = "sms_spam_collection/SMSSpamCollection.tsv"



def create_balanced_dataset(df):
    num_spam = df[df["Label"] == "spam"].shape[0]
    ham_subset = df[df["Label"] == "ham"].sample(
        num_spam,random_state=123
    )

    balanced_df = pd.concat(
        [ham_subset,df[df["Label"] == "spam"]])
    return balanced_df

def train_test_val_split(df,train_frac,val_frac):

    df = df.sample(
            frac=1,random_state=123
        ).reset_index(drop=True)
    #shuffle the entire data frame and reindex

    train_end = int(len(df) * train_frac)
    validation_end = train_end + int(len(df) * val_frac)

    train_df = df[:train_end]
    val_df = df[train_end:validation_end]
    test_df = df[validation_end:]

    return train_df,val_df,test_df


df = pd.read_csv(
        data_file_path,sep="\t",header=None,names=["Label","Text"])



balanced_df = create_balanced_dataset(df)
balanced_df["Label"] = balanced_df["Label"].map(
        {"ham":0,"spam":1})
print(balanced_df.head())
train_df,validation_df,test_df = train_test_val_split(
    balanced_df,0.7,0.1)


train_df.to_csv("train.csv",index=None)
validation_df.to_csv("validation.csv",index=None)
test_df.to_csv("test.csv",index=None)
