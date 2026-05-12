#!/usr/bin/env python
# coding: utf-8

# **Name:** Ashton Reyes

# ## Importing libraries

# In[1]:


import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ## Task 1

# In[2]:


# Load the dataset
df = pd.read_csv("AB_NYC_2019.csv")

# Seeing the data
df.head()


# In[3]:


# Dataset information
df.info()


# In[4]:


# Dataset description
df.describe()


# **Examining the dataset (Task 1):**
# 
# - The dataset has 16 columns and 48,895 entries.
# - Columns include useful information (id, name, host_id, host_name, neighbourhood_group, neighbourhood, latitude, longitude, room type, price, minimum_nights, reviews, and availability).
# - Noticing possible outliers (very large maximum values comapred to median

# ### Data cleaning (Task 1)
# 
# - First, check for missing values in each column and decide whether to drop or fill them.
# - Then, remove listings with unrealistic price. 
# - Also, remove listings with unrealistic minimum_nights values.
# - When finished, I will use the cleaned dataset for all further analysis.

# In[5]:


# First, checking for missing values
df.isnull().sum()


# In[6]:


# Checking percentage to see if it is safe to drop the value
(df.isnull().sum() / len(df)) * 100


# **Missing values:**
# - Almost no missing values from most columns which is good.
# - Around 20% of the rows have missing values for `last_review` and `reviews_per_month`.
# - Because `last_review` and `reviews_per_month` are not required for all tasks, I will keep these rows and treat missing values as "no reviews" rather than dropping a large portion of the dataset.

# ### Exploring outliers

# In[7]:


# Histograms for visualization

plt.figure(figsize=(12, 4))

# Price histogram 
plt.subplot(1, 2, 1)
sns.histplot(df['price'], bins=50, kde=False)
plt.xlim(0, 1000) 
plt.title('Price distribution (capped at 1000)')
plt.xlabel('Price')
plt.ylabel('Count')

# Minimum nights histogram 
plt.subplot(1, 2, 2)
sns.histplot(df['minimum_nights'], bins=50, kde=False)
plt.xlim(0, 365) 
plt.title('Minimum nights distribution (capped at 365)')
plt.xlabel('Minimum nights')
plt.ylabel('Count')

plt.tight_layout()
plt.show()


# In[8]:


# Removing unrealistic outliers 
# Bounds for outliers for each variable
price_lower_bound = 1
price_upper_bound = 1000
min_nights_lower_bound = 1
min_nights_upper_bound = 365

# Apply the filters to create a cleaned dataset
df_clean = df[
    (df['price'] >= price_lower_bound) &
    (df['price'] <= price_upper_bound) &
    (df['minimum_nights'] >= min_nights_lower_bound) &
    (df['minimum_nights'] <= min_nights_upper_bound)
].copy()

# Check the changes
print("Original rows:", len(df))
print("Cleaned rows:", len(df_clean))


# **Outlier removal (Task 1)**
# 
# - Original dataset had 48,895 entries.
# - Cleaned dataset has 48,631 entries.
# - I removed entries with negative prices or prices greater than 1,000, and entries with minimum_nights less than 1 or greater than 365.
# - These extreme values are rare and likely unrealistic, so removing them reduces the impact of outliers while keeping almost all normal listings.

# ## Task 2

# In[9]:


# I will now only use the cleaned dataset for further analysis
print("Rows in df_clean:", len(df_clean))

# Average price and count per neighbourhood within each neighbourhood_group
neighbourhood_stats = (
    df_clean
    .groupby(['neighbourhood_group', 'neighbourhood'])
    .agg(
        avg_price=('price', 'mean'),
        listings_count=('id', 'count')
    )
    .reset_index()
)

# Keep only neighbourhoods with more than 5 listings
neighbourhood_stats = neighbourhood_stats[neighbourhood_stats['listings_count'] > 5]

neighbourhood_stats.head()


# ### Task 2(a)

# In[10]:


# List for top 5 and bot 5
top_list = []
bottom_list = []

for group_name, group_df in neighbourhood_stats.groupby('neighbourhood_group'):
    # Sort neighbourhoods first to make it easy to get top 5 and bot 5
    sorted_group = group_df.sort_values('avg_price')

    # Bottom 5 in this group
    bottom_5 = sorted_group.head(5).copy()
    bottom_5['price_rank'] = 'Bottom 5'
    bottom_5['group'] = group_name
    bottom_list.append(bottom_5)

    # Top 5 in this group
    top_5 = sorted_group.tail(5).copy()
    top_5['price_rank'] = 'Top 5'
    top_5['group'] = group_name
    top_list.append(top_5)

# Combining
bottom_5_all = pd.concat(bottom_list, ignore_index=True)
top_5_all = pd.concat(top_list, ignore_index=True)

# DataFrame for good visualization
top_bottom_neighbourhoods = pd.concat([top_5_all, bottom_5_all], ignore_index=True)

top_bottom_neighbourhoods


# ### Task 2(a) – Top 5 and Bottom 5 neighbourhoods
# 
# I transitioned to the cleaned dataset (`df_clean`), I computed the average price and number of listings for each combination of `neighbourhood_group` and `neighbourhood`. I kept only neighbourhoods with more than 5 listings. Then, for each neighbourhood_group (Bronx, Brooklyn, Manhattan, Queens, Staten Island), I sorted neighbourhoods by average price and selected the Top 5 and Bottom 5 neighbourhoods to make it easier to sort.
# 
# In total this gives 50 neighbourhoods. For example, in the Bronx some of the more expensive neighbourhoods include Westchester Square and Unionport, while in Staten Island some of the cheaper neighbourhoods include New Springville and Tompkinsville. These results will be used to understand how prices vary within and across neighbourhood groups.

# ### Task 2(b)

# In[11]:


# Average price per neighbourhood_group 
group_price_stats = (
    df_clean
    .groupby('neighbourhood_group')
    .agg(
        avg_price=('price', 'mean'),
        median_price=('price', 'median'),
        listings_count=('id', 'count')
    )
    .reset_index()
)

group_price_stats


# In[12]:


# For visualization
plt.figure(figsize=(6, 4))

sns.barplot(
    data=group_price_stats,
    x='neighbourhood_group',
    y='avg_price',
    order=group_price_stats.sort_values('avg_price')['neighbourhood_group']
)

plt.title('Average Airbnb price by neighbourhood group')
plt.xlabel('Neighbourhood group')
plt.ylabel('Average price')
plt.tight_layout()
plt.show()


# The bar plot shows the average prices differing between neighbourhood groups. For example, Manhattan has the highest average price, followed by Brooklyn, while Queens, the Bronx, and Staten Island have noticeably lower average prices. It can be inferred that staying in Manhattan or Brooklyn is more expensive that in Bronx or Queens.

# ## Task 3

# I'm thinking I focus on numeric features that are relevant to listing activity and availability such as `price`, `minimum_nights`, `number_of_reviews`, `reviews_per_month`, `calculated_host_listings_count`, and `availability_365`. I will compute Pearson correlations between these variables using the cleaned dataset.

# In[13]:


# Select numeric features of interest from the cleaned dataset
features = [
    'price',
    'minimum_nights',
    'number_of_reviews',
    'reviews_per_month',
    'calculated_host_listings_count',
    'availability_365'
]

corr_matrix = df_clean[features].corr(method='pearson')
corr_matrix


# In[14]:


# Plotting heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(
    corr_matrix,
    annot=True,
    cmap='coolwarm',
    vmin=-1,
    vmax=1,
    square=True
)
plt.title('Pearson correlation heatmap of selected features')
plt.tight_layout()
plt.show()


# In[15]:


# Look at correlation pairs sorted by strength excluding the 1s
corr_pairs = (
    corr_matrix
    .where(~np.eye(corr_matrix.shape[0], dtype=bool))  
    .stack()
    .reset_index()
)
corr_pairs.columns = ['feature_1', 'feature_2', 'correlation']

# Sort by absolute correlation strength (highest first)
corr_pairs_sorted = corr_pairs.reindex(
    corr_pairs['correlation'].abs().sort_values(ascending=False).index
)

corr_pairs_sorted.head(10)


# ### Interpretation of the correlation heatmap (Task 3)
# 
# After making the Pearson correlation heatmap, I noticed that strongest positive correlation among the selected features is 'number_of_reviews' and 'reviews_per_month' (around 0.55). This has some logic, has listings that recieve many total reviews tend to also recieve reviews more frequently each month. I noticed a weaker positive correlation between 'calculated_host_listings_count' and 'availability_365', and between review-related variables and 'availability_365', which is suggesting that hosts with more listings and properties with higher availability may receive reviews more regularly.
# 
# There really is no strong negative correlations among the features, and most other realtionships appear to be somewhat weak. Overall, the heatmap suggests that the review activity variables are more or less related to each other and tok availability, whereas 'price' and 'minimum_nights' do not show a strong linear relationship with any other features.

# ## Task 4 

# ### Task 4(a)

# In[16]:


# Plotting scatter plot of listings with price < 1000, with color for visualization
plt.figure(figsize=(8, 6))
sns.scatterplot(
    data=df_clean,
    x='longitude',
    y='latitude',
    hue='neighbourhood_group',
    alpha=0.4,
    s=10
)
plt.title('Airbnb listings in NYC by neighbourhood group')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.legend(title='Neighbourhood group')
plt.tight_layout()
plt.show()


# ### Task 4(b)

# In[17]:


# Plotting a scatter plot of listings with price < 1000, colored by price
price_filtered = df_clean[df_clean['price'] < 1000]

plt.figure(figsize=(8, 6))
scatter = plt.scatter(
    price_filtered['longitude'],
    price_filtered['latitude'],
    c=price_filtered['price'],
    cmap='viridis',
    alpha=0.5,
    s=10
)
plt.title('Airbnb listings (price < 1000) colored by price')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
cbar = plt.colorbar(scatter)
cbar.set_label('Price')
plt.tight_layout()
plt.show()


# First scatterplot:
# The different neighbourhood groups occupy distinct regions of the NYC map: Manhattan and Brooklyn appear as dense clusters, while Queens, the Bronx, and Staten Island are more spread out. 
# 
# Second scatterplot: 
# Points are colored by price for listings with price < 1000, the highest-priced listings are concentrated mainly in Manhattan (and to a lesser extent parts of Brooklyn). This suggests that Manhattan is the most expensive neighbourhood group overall.

# In[18]:


from wordcloud import WordCloud, STOPWORDS
print("wordcloud imported successfully")


# ## Task 5

# In[19]:


# Building a single text string
names_series = df_clean['name'].dropna().astype(str)
text = " ".join(names_series)


# In[20]:


len(text)


# In[21]:


# Wprds to ignore
stopwords = set(STOPWORDS)
stopwords.update(["nyc", "new", "york", "airbnb"])  

# Generate the word cloud 
wordcloud = WordCloud(
    width=800,
    height=400,
    background_color="white",
    stopwords=stopwords,
    collocations=False
).generate(text)

# Plot the word cloud
plt.figure(figsize=(10, 5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis("off")
plt.title("Word cloud of Airbnb listing names")
plt.tight_layout()
plt.show()


# The word cloud of listing names highlights the most frequently used words by hosts. There are words that are much bigger in size compared to other words. Noticable words are "bedroom, "room", and "private" can suggest that hosts stress room types more often. This visualization, visually appealing, makes it very easy to see common marketing themes.

# ## Task 6

# In[22]:


# Finding hosts with the greatest number of listings
top_hosts = (
    df_clean
    .groupby(['host_id', 'host_name'])
    .agg(
        listings_count=('id', 'count'),
        avg_price=('price', 'mean'),
        avg_reviews_per_month=('reviews_per_month', 'mean')
    )
    .reset_index()
    .sort_values('listings_count', ascending=False)
)

# Showing the top 10 
top_hosts.head(10)


# In[23]:


# Visulizaiton
top_10_hosts = top_hosts.head(10).copy()

plt.figure(figsize=(8, 5))
sns.barplot(
    data=top_10_hosts,
    x='listings_count',
    y='host_name',
    orient='h'
)
plt.title('Top 10 hosts by number of listings')
plt.xlabel('Number of listings')
plt.ylabel('Host name')
plt.tight_layout()
plt.show()


# The bar chart shows the 10 busiest hosts ranked by how many listings they manage. We can see the more popular hosts such as "Sonder (NYC)" and "Blueground" control around 100 or more properties which is much higher that the typical individual host. It can be inferred that many of the busiest hosts in the dataset are more corporate operators that could be managing large portfolios of listings.

# In[24]:


# Activity by neighbourhood_group
group_activity = (
    df_clean
    .groupby('neighbourhood_group')
    .agg(
        total_listings=('id', 'count'),
        avg_host_listings=('calculated_host_listings_count', 'mean'),
        avg_price=('price', 'mean')
    )
    .reset_index()
)

group_activity


# In[25]:


# Plotting the total listings
plt.figure(figsize=(7, 4))
sns.barplot(
    data=group_activity,
    x='neighbourhood_group',
    y='total_listings',
    order=group_activity.sort_values('total_listings')['neighbourhood_group']
)
plt.title('Total listings by neighbourhood group')
plt.xlabel('Neighbourhood group')
plt.ylabel('Total listings')
plt.tight_layout()
plt.show()


# ### Analysis (Task 6)
# 
# The borough based bar chart shows that Manhattan and Brooklyn dominate the market, each with around or above 20,000 listings, while Queens has a moderate number of listings (around 5,000). We can see that Bronx and Staten Island pale in comparison with much shorter bars meaning very few listings. It can be inferred that Airbnb activity is heavily focused in more tourist-oriented boroughs.

# ## Task 7

# In[26]:


# Plotting number_of_reviews vs price
plt.figure(figsize=(7, 5))
sns.scatterplot(
    data=df_clean,
    x='number_of_reviews',
    y='price',
    alpha=0.3
)
plt.title('Price vs number of reviews')
plt.xlabel('Number of reviews')
plt.ylabel('Price')
plt.tight_layout()
plt.show()


# This scatter plot compares the number of reviews with the listing price. Most of the listings with the high numbers of reviews have somewhat moderate prices. However, the more expensive listings have a lot more fewer reviews. It can be inferred that the more afforable properties attract more bookings over time and naturally gain much more reviews, compared to the higher priced listings which get booked a lot less frequently.

# In[27]:


room_group_counts = (
    df_clean
    .groupby(['neighbourhood_group', 'room_type'])
    .size()
    .reset_index(name='count')
)

room_group_counts


# In[28]:


# Plotting room type distribution across neighbourhood_group
plt.figure(figsize=(8, 5))
sns.barplot(
    data=room_group_counts,
    x='neighbourhood_group',
    y='count',
    hue='room_type'
)
plt.title('Room type counts by neighbourhood group')
plt.xlabel('Neighourhood group')
plt.ylabel('Number of listings')
plt.tight_layout()
plt.show()


# Based on this plot, entire home/apt listings dominate in Manhattan and Brooklyn. Queens and Bronx have more private rooms than home/apt listings which is interesting. Staten Island bars as usual are very short. It can be inferred that apartments are more popular in Manhattan and Brooklyn whereas more private rooms are preferred in places like Queens and Bronx.

# ## Task 8

# I've made headings for each Task making sure they are split by sections. All plots I've made have descriptive titles, labeled axis, and legends for when there are multiple groups to remove abiguiity. I've strictly used the clean dataset after removing any outliers and added comments to any graphs being made and to document steps.

# In[ ]:




