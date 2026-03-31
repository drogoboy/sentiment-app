# backend/get_dataset.py
from datasets import load_dataset
import pandas as pd
from pathlib import Path

print("Building dataset...")

# Load Yelp (already cached)
dataset = load_dataset("yelp_polarity")
df_train = pd.DataFrame(dataset["train"])

df = pd.DataFrame({
    "text": df_train["text"],
    "sentiment": df_train["label"].apply(
        lambda x: "positive" if x == 1 else "negative"
    )
})

df["length"] = df["text"].apply(len)
df = df[df["length"] > 100]
df = df.groupby("sentiment", group_keys=False).apply(
    lambda x: x.sample(5000, random_state=42)
).reset_index(drop=True)

# ── Short negative phrases (the model was missing these) ──
short_negatives = [
    "the product is bad", "very bad quality", "terrible product",
    "worst purchase ever", "completely useless", "total waste of money",
    "extremely disappointing", "poor quality", "does not work",
    "broken on arrival", "stopped working quickly", "not worth it",
    "horrible experience", "very poor build", "cheaply made",
    "fell apart quickly", "bad product", "not good at all",
    "low quality item", "very disappointing", "waste of money",
    "terrible quality", "awful product", "defective item",
    "completely broken", "very bad", "poor performance",
    "not recommended", "bad experience", "cheap and flimsy",
    "stopped working", "broke after one use", "garbage product",
    "do not buy", "regret buying this", "very low quality",
    "not durable", "bad build quality", "poorly made",
    "disappointed with quality", "not as described",
] * 50  # 2000 short negative examples

# ── Short positive phrases ──
short_positives = [
    "the product is great", "excellent quality", "amazing product",
    "best purchase ever", "highly recommended", "works perfectly",
    "great value for money", "very satisfied", "love this product",
    "outstanding quality", "superb build quality", "fantastic item",
    "exceeded expectations", "very happy with purchase", "perfect product",
    "brilliant quality", "top notch product", "very well made",
    "great product", "awesome quality", "works like a charm",
    "premium feel and quality", "very good product", "impressed with quality",
    "five stars", "absolutely love it", "perfect fit",
    "great build quality", "very durable", "good value",
    "nice product", "good quality", "works great",
    "very pleased", "happy with this", "solid product",
    "good purchase", "worth every penny", "great performance",
    "highly satisfied", "excellent value",
] * 50  # 2000 short positive examples

short_neg_df = pd.DataFrame({
    "text": short_negatives[:2000],
    "sentiment": "negative"
})
short_pos_df = pd.DataFrame({
    "text": short_positives[:2000],
    "sentiment": "positive"
})

# ── Neutral examples ──
neutral_texts = [
    "the package arrived on time", "delivered within 3 days",
    "shipping was standard", "arrived as scheduled",
    "package was delivered", "came in original packaging",
    "delivery took one week", "received the item",
    "product was shipped promptly", "standard delivery time",
    "arrived in expected timeframe", "dispatched quickly",
    "the product is black", "comes in two sizes",
    "made of plastic material", "weighs about 500 grams",
    "dimensions are as listed", "available in multiple colors",
    "requires 2 AA batteries", "compatible with standard chargers",
    "measures 10 by 5 inches", "the box contains one unit",
    "instruction manual is included", "has a one year warranty",
    "does what it says", "works as described",
    "functions as expected", "it is what it is",
    "product matches description", "looks like the picture",
    "similar to other products", "average build quality",
    "standard product", "typical for this price range",
    "meets basic requirements", "acceptable quality",
    "nothing special about it", "ordinary product",
    "product is okay", "neither good nor bad",
    "got what i ordered", "product is as advertised",
    "it serves its purpose", "normal product experience",
    "item is functional", "works fine for now",
    "no complaints so far", "no issues yet",
] * 110  # ~5000 neutral examples

neutral_df = pd.DataFrame({
    "text": neutral_texts[:5000],
    "sentiment": "neutral"
})

# ── Combine all ──
final_df = pd.concat(
    [df[["text", "sentiment"]], short_neg_df, short_pos_df, neutral_df],
    ignore_index=True
).sample(frac=1, random_state=42).reset_index(drop=True)

output = Path(__file__).parent / "dataset" / "real_sentiment_dataset.csv"
output.parent.mkdir(exist_ok=True)
final_df.to_csv(output, index=False)
print(f"\n✅ Saved {len(final_df)} rows to {output}")
print(final_df["sentiment"].value_counts())