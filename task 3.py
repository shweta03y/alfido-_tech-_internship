import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
#basic information
df=pd.read_csv(r"C:\Users\DELL\Desktop\comments.csv")
print("\nFirst 5 rows of data:")
print(df.head())

# 2. Clean Column Names (important because your file had duplicates)
df.columns = [
    "comment_id",
    "comment",
    "user_id",
    "photo_id",
    "created_timestamp",
    "posted_date",
    "emoji_used",
    "hashtags_used",]

# Convert numeric columns
df["hashtags_used"] = pd.to_numeric(df["hashtags_used"], errors="coerce")


# 3. Basic Statistics
print("\nDataset Summary:")
print(df.describe(include='all'))

# 4. Visualization 1: Emoji Usage Distribution
emoji_counts = df["emoji_used"].value_counts().head()

plt.figure(figsize=(8,5))
emoji_counts.plot(kind="bar")
plt.title("Emoji Usage Distribution")
plt.xlabel("Emoji Used (yes/no)")
plt.ylabel("Number of Comments")
plt.show()

# 5. Visualization 2: Distribution of Hashtag Count
plt.figure(figsize=(8,5))
plt.bar(df["hashtags_used"].value_counts().index,
        df["hashtags_used"].value_counts().values)
plt.title("Hashtag Count Distribution")
plt.xlabel("Number of Hashtags")
plt.ylabel("Number of Comments")
plt.show()
# 6. Visualization 3: Comments per User
user_counts = df["user_id"].value_counts().head().sort_index()

plt.figure(figsize=(8,5))
plt.plot(user_counts.index, user_counts.values)
plt.title("Comments per User")
plt.xlabel("User ID")
plt.ylabel("Number of Comments")
plt.grid(True)
plt.show()

# 7. Visualization 4: Emoji vs Hashtag Count (Comparison)
emoji_group = df.groupby("emoji_used")["hashtags_used"].mean().head()

plt.figure(figsize=(8,5))
plt.bar(emoji_group.index, emoji_group.values)
plt.title("Average Hashtags Used Based on Emoji Usage")
plt.xlabel("Emoji Used")
plt.ylabel("Average Hashtag Count")
plt.show()
