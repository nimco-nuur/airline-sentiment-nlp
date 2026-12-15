from datasets import load_dataset

ds = load_dataset("osanseviero/twitter-airline-sentiment")
df = ds["train"].to_pandas()
print(df.shape)   

df.to_csv("dataset/Tweets.csv", index=False)
print("Saved dataset/Tweets.csv")