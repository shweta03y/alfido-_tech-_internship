import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
#basic information
data=pd.read_csv(r"C:\Users\DELL\Desktop\zomato.csv")
df=pd.DataFrame(data)
"""print("the first 5 rows of the dataset")
print(data.head())
print(data.info())
print(data.describe())
print("the columns of given data set",data.columns)"""
#data cleaning by removing null values and duplicates values
a=data.isnull().sum()
print("missing values")
print()
print(a)
data.drop_duplicates(inplace=True)
data.dropna(inplace=True)
b=data.isnull().sum()
print(b)
# exploratory data analysis(EDA)
#1.distribution of rating
c=plt.figure(figsize=(8,5))
rating_counts=data["rate"].value_counts().sort_index()
print(rating_counts.sum())
sns.barplot(x=rating_counts.index,y=rating_counts.values)
plt.title("distribution of restaurant ratings")
plt.xlabel("count")
plt.ylabel("rating")
plt.show()
#2.Top 10 locations with most restaurants
plt.figure(figsize=(10,6))
top_locations=data["location"].value_counts().head(10)
sns.barplot(y=top_locations.values,x=top_locations.index,color="skyblue",edgecolor="black")
plt.title("top 10 locations with most restaurants")
plt.xlabel("locations")
plt.ylabel("number of restaurants")
plt.show()
#average rating by restaurants
plt.figure(figsize=(10,6))
data["rate"]=data["rate"].astype(str)
data["rate"]=data["rate"].apply(lambda x:x.replace("rated",'').replace("/5",'').strip())
data["rate"]=pd.to_numeric(data["rate"],errors="coerce")
data_type=data.dropna(subset=["listed_in(type)","rate"])
avg_rating=data_type.groupby("listed_in(type)")["rate"].mean().sort_values(ascending=False).head(10)
sns.barplot(y=avg_rating.values,x=avg_rating.index,color="skyblue",edgecolor="black")
plt.ylabel("average rating by retaurant type")
plt.xlabel("average rating")
plt.show()
#4.rating by onilne order availability
plt.figure(figsize=(6,5))
sns.boxplot(x="online_order",y="rate",data=data)
plt.title("ratings by online order availability")
plt.xlabel("online order available")
plt.ylabel("rating")
plt.show()
#cost of two vs rating
plt.figure(figsize=(8,5))
sns.scatterplot(x="approx_cost(for two people)",y="rate",data=data,color="purple",alpha=0.6)
plt.title("cost for two vs rating")
plt.xlabel("approx cost for two")
plt.ylabel("rating")
plt.show()






