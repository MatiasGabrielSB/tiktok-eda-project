#!/usr/bin/env python
# coding: utf-8

# # **TikTok Project**

# Welcome to the TikTok Project!
# 
# You have just started as a data professional at TikTok.
# 
# The team is still in the early stages of the project. You have received notice that your team has been given access to TikTok's data. To gain clear insights to prepare for a claims classification model, TikTok's provided data must be examined to begin the process of exploratory data analysis (EDA).
# 
# A notebook was structured and prepared to help you in this project. Please complete the following questions.

# # **Course 1 End-of-course project: Inspect and analyze data**
# 
# *This activity has three parts:*
# 
# **Part 1:** Understand the situation
# * How can you best prepare to understand and organize the provided TikTok information?
# 
# **Part 2:** Understand the data
# 
# * Create a pandas dataframe for data learning and future exploratory data analysis (EDA) and statistical activities
# 
# * Compile summary information about the data to inform next steps
# 
# **Part 3:** Understand the variables
# 
# * Use insights from your examination of the summary data to guide deeper investigation into variables
# 
# <br/>
# 
# Follow the instructions and answer the following questions to complete the activity. Then, you will complete an Executive Summary using the questions listed on the PACE Strategy Document.
# 
# Be sure to complete this activity before moving on. The next course item will provide you with a completed exemplar to compare to your own work.

# # **Identify data types and compile summary information**
# 

# Throughout these project notebooks, you'll see references to the problem-solving framework PACE. The following notebook components are labeled with the respective PACE stage: Plan, Analyze, Construct, and Execute.
# 
# # **PACE stages**
# 
# <img src="images/Pace.png" width="100" height="100" align=left>
# 
#    *        [Plan](#scrollTo=psz51YkZVwtN&line=3&uniqifier=1)
#    *        [Analyze](#scrollTo=mA7Mz_SnI8km&line=4&uniqifier=1)
#    *        [Construct](#scrollTo=Lca9c8XON8lc&line=2&uniqifier=1)
#    *        [Execute](#scrollTo=401PgchTPr4E&line=2&uniqifier=1)

# <img src="images/Plan.png" width="100" height="100" align=left>
# 
# 
# ## **PACE: Plan**
# 
# Consider the questions in your PACE Strategy Document and those below to craft your response:
# 
# 

# ### **Task 1. Understand the situation**
# 
# *   How can you best prepare to understand and organize the provided information?
# 
# 
# *Begin by exploring your dataset and consider reviewing the Data Dictionary.*

# To effectively prepare and organize the TikTok data, the first step is to review the data dictionary to understand the meaning of each column and its relationship to the business objective (classifying videos as either claims or opinions). Next, the dataset should be loaded into a pandas DataFrame to inspect its structure, identify null values, verify data types, and calculate initial descriptive statistics.

# <img src="images/Analyze.png" width="100" height="100" align=left>
# 
# ## **PACE: Analyze**
# 
# Consider the questions in your PACE Strategy Document to reflect on the Analyze stage.

# ### **Task 2a. Imports and data loading**
# 
# Start by importing the packages that you will need to load and explore the dataset. Make sure to use the following import statements:
# *   `import pandas as pd`
# 
# *   `import numpy as np`
# 

# In[2]:


# Import packages
import pandas as pd
import numpy as np


# Then, load the dataset into a dataframe. Creating a dataframe will help you conduct data manipulation, exploratory data analysis (EDA), and statistical activities.
# 
# **Note:** As shown in this cell, the dataset has been automatically loaded in for you. You do not need to download the .csv file, or provide more code, in order to access the dataset and proceed with this lab. Please continue with this activity by completing the following instructions.

# In[3]:


# Load dataset into dataframe
data = pd.read_csv("tiktok_dataset.csv")


# ### **Task 2b. Understand the data - Inspect the data**
# 
# View and inspect summary information about the dataframe by **coding the following:**
# 
# 1. `data.head(10)`
# 2. `data.info()`
# 3. `data.describe()`
# 
# *Consider the following questions:*
# 
# **Question 1:** When reviewing the first few rows of the dataframe, what do you observe about the data? What does each row represent? 
# 
# Each row represents a unique TikTok video along with its metadata (duration, transcription text, engagement metrics) and categorical labels (claim_status, verified_status, author_ban_status).
# 
# **Question 2:** When reviewing the `data.info()` output, what do you notice about the different variables? Are there any null values? Are all of the variables numeric? Does anything else stand out?
# 
# The DataFrame contains 19,382 rows and 12 columns across three data types: 5 float64, 3 int64, and 4 object. Seven columns (claim_status, video_transcription_text, and all five engagement count columns) have 19,084 non-null values, meaning there are 298 missing values (1.54%) in each of those columns.
# 
# **Question 3:** When reviewing the `data.describe()` output, what do you notice about the distributions of each variable? Are there any questionable values? Does it seem that there are outlier values?
# 
# Video duration is evenly distributed between 5 and 60 seconds (mean: 32.42 s, median: 32.0 s). In contrast, all engagement metrics are heavily right-skewed with large standard deviations and extreme upper values—for example, video_view_count ranges from 20 to 999,817 with a median of 9,954.5 but a mean of 254,708.56, and video_comment_count has a median of 9 but a maximum of 9,599—indicating strong outliers.
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 
# 

# In[3]:


# Display and examine the first ten rows of the dataframe
data.head(10)


# In[4]:


# Get summary info
data.info()


# In[5]:


# Get summary statistics
data.describe()


# Question 1 (head): Each row represents a unique TikTok video posted on the platform, along with metadata about the video (duration, transcript, views, likes, comments, shares), the claim status (`claim_status`), and the author's status (`author_ban_status`, `verified_status`).
# 
# Question 2 (info): Compare the total number of rows with the count of non-null values in each column to identify where data is missing. Note that there is a mix of categorical (`object`), integer (`int64`), and floating-point (`float64`) variables.
# 
# Question 3 (describe): Check for significant differences between the 75th percentile and the maximum value, or between the mean and the median (50th percentile), for metrics such as views, likes, and comments; such differences indicate right-skewed distributions and the presence of outliers.

# ### **Task 2c. Understand the data - Investigate the variables**
# 
# In this phase, you will begin to investigate the variables more closely to better understand them.
# 
# You know from the project proposal that the ultimate objective is to use machine learning to classify videos as either claims or opinions. A good first step towards understanding the data might therefore be examining the `claim_status` variable. Begin by determining how many videos there are for each different claim status.

# In[6]:


# What are the different values for claim status and how many of each are in the data?
data['claim_status'].value_counts()
# The dataset is well balanced between the two labeled classes: 9,608 claims (50.35% of labeled data) and 9,476 opinions (49.65% of labeled data), excluding the 298 null entries.


# **Question:** What do you notice about the values shown?

# Next, examine the engagement trends associated with each different claim status.
# 
# Start by using Boolean masking to filter the data according to claim status, then calculate the mean and median view counts for each claim status.

# In[7]:


# What is the average view count of videos with "claim" status?
claims = data[data['claim_status'] == 'claim']
print('Mean view count claims:', claims['video_view_count'].mean())
print('Median view count claims:', claims['video_view_count'].median())
# Within each category, the mean and median are nearly identical (claim: mean 501,029.45 vs. median 501,555.0; opinion: mean 4,956.43 vs. median 4,953.0). However, claim videos average more than 100 times the views of opinion videos.


# In[8]:


# What is the average view count of videos with "opinion" status?
opinions = data[data['claim_status'] == 'opinion']
print('Mean view count opinions:', opinions['video_view_count'].mean())
print('Median view count opinions:', opinions['video_view_count'].median())
# There are far more banned authors in the claim category (1,439) than in the opinion category (196)—more than 7 times as many—and over 3 times as many authors under review (1,603 vs. 463). This likely occurs because claim videos are subject to stricter moderation policies or are more likely to violate community guidelines.


# **Question:** What do you notice about the mean and media within each claim category?
# 
# Now, examine trends associated with the ban status of the author.
# 
# Use `groupby()` to calculate how many videos there are for each combination of categories of claim status and author ban status.

# In[9]:


# Get counts for each group combination of claim status and author ban status
data.groupby(['claim_status', 'author_ban_status']).count()[['#']]
# There are far more banned authors in the claim category (1,439) than in the opinion category (196)—more than 7 times as many—and over 3 times as many authors under review (1,603 vs. 463). This likely occurs because claim videos are subject to stricter moderation policies or are more likely to violate community guidelines.


# **Question:** What do you notice about the number of claims videos with banned authors? Why might this relationship occur?
# 
# Continue investigating engagement levels, now focusing on `author_ban_status`.
# 
# Calculate the median video share count of each author ban status.

# In[11]:


# What's the median video share count of each author ban status?
data.groupby(['author_ban_status']).median(numeric_only=True)[['video_share_count']]
# Banned authors have a median share count of 14,468, which is 33 times higher than that of active authors (437). Authors under review also show a much higher median (9,444).


# **Question:** What do you notice about the share count of banned authors, compared to that of active authors? Explore this in more depth.
# 
# Use `groupby()` to group the data by `author_ban_status`, then use `agg()` to get the count, mean, and median of each of the following columns:
# * `video_view_count`
# * `video_like_count`
# * `video_share_count`
# 
# Remember, the argument for the `agg()` function is a dictionary whose keys are columns. The values for each column are a list of the calculations you want to perform.

# In[10]:


data.groupby(['author_ban_status']).agg(
    {'video_view_count': ['count', 'mean', 'median'],
     'video_like_count': ['count', 'mean', 'median'],
     'video_share_count': ['count', 'mean', 'median']}
)
# Videos from banned and under review authors receive substantially more views, likes, and shares than videos from active authors (e.g., median views of 448,201 for banned and 365,245.5 for under review vs. 8,616 for active). Across groups—especially active authors—the mean is much larger than the median, showing that a subset of high-engagement videos pulls the averages upward.


# **Question:** What do you notice about the number of views, likes, and shares for banned authors compared to active authors?
# 
# Now, create three new columns to help better understand engagement rates:
# * `likes_per_view`: represents the number of likes divided by the number of views for each video
# * `comments_per_view`: represents the number of comments divided by the number of views for each video
# * `shares_per_view`: represents the number of shares divided by the number of views for each video

# In[12]:


# Create a likes_per_view column
data['likes_per_view'] = data['video_like_count'] / data['video_view_count']

# Create a comments_per_view column
data['comments_per_view'] = data['video_comment_count'] / data['video_view_count']

# Create a shares_per_view column
data['shares_per_view'] = data['video_share_count'] / data['video_view_count']
# Claim videos achieve much higher view counts and higher engagement rates per view than opinion videos across all author ban statuses. For claims, mean likes_per_view is ~0.33–0.35 (vs. ~0.21–0.23 for opinions), comments_per_view is ~0.0014 (vs. ~0.0004–0.0005), and shares_per_view is ~0.065–0.068 (vs. ~0.041–0.044). Once a video is viewed, engagement rate correlates primarily with claim_status rather than author_ban_status.


# Use `groupby()` to compile the information in each of the three newly created columns for each combination of categories of claim status and author ban status, then use `agg()` to calculate the count, the mean, and the median of each group.

# In[13]:


data.groupby(['claim_status', 'author_ban_status']).agg(
    {'likes_per_view': ['count', 'mean', 'median'],
     'comments_per_view': ['count', 'mean', 'median'],
     'shares_per_view': ['count', 'mean', 'median']}
)


# **Question:**
# 
# How does the data for claim videos and opinion videos compare or differ? Consider views, comments, likes, and shares.
# 
# Claim videos have a much higher view count than opinion videos, and they also generate higher engagement rates per view across every metric (likes_per_view, comments_per_view, and shares_per_view), regardless of the author's ban status. Specifically, claim videos average roughly 0.33–0.35 likes per view (vs. 0.21–0.23 for opinions), 0.0014 comments per view (vs. 0.0004–0.0005 for opinions), and 0.065–0.068 shares per view (vs. 0.041–0.044 for opinions).
# 
# This shows that once a video is viewed, its engagement rate is much more closely related to claim_status than to author_ban_status. Additionally, while banned authors have slightly higher like and share rates within claim videos, for opinion videos both active and under-review authors actually achieve higher engagement rates than banned authors.

# <img src="images/Construct.png" width="100" height="100" align=left>
# 
# ## **PACE: Construct**
# 
# **Note**: The Construct stage does not apply to this workflow. The PACE framework can be adapted to fit the specific requirements of any project.
# 
# 
# 

# <img src="images/Execute.png" width="100" height="100" align=left>
# 
# ## **PACE: Execute**
# 
# Consider the questions in your PACE Strategy Document and those below to craft your response.

# ### **Given your efforts, what can you summarize for Rosie Mae Bradshaw and the TikTok data team?**
# 
# *Note for Learners: Your answer should address TikTok's request for a summary that covers the following points:*
# 
# *   What percentage of the data is comprised of claims and what percentage is comprised of opinions?
# *   What factors correlate with a video's claim status?
# *   What factors correlate with a video's engagement level?
# 

# *   What percentage of the data is comprised of claims and what percentage is comprised of opinions?
# 
# Of the 19,382 total videos, 9,608 (49.57%) are labeled as claims, 9,476 (48.89%) as opinions, and 298 (1.54%) have missing labels. Among labeled videos (19,084), the split is almost even: 50.35% claims and 49.65% opinions.
# *   What factors correlate with a video's claim status?
# 
# Engagement volume and author ban status strongly correlate with claim status. Claim videos average over 501,000 views compared to ~4,956 for opinions, and they account for the vast majority of banned authors (1,439 vs. 196) and authors under review (1,603 vs. 463).
# *   What factors correlate with a video's engagement level?
# 
# In absolute terms, videos from banned and under-review authors generate far more views, likes, and shares (partly because most of those videos are claims). When normalized per view (likes_per_view, comments_per_view, shares_per_view), engagement rates are consistently higher for claim videos regardless of ban status, making both engagement volume and engagement rates strong candidate features for the classification model.

# In[4]:


import matplotlib.pyplot as plt

# Calculate average views by category
mean_views = data.groupby('claim_status')['video_view_count'].mean()

# Create a bar chart
fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(mean_views.index, mean_views.values, color=['#FE2C55', '#25F4EE'], width=0.5)

# Titles and formatting
ax.set_title('Average views: Claim vs. Opinion', fontsize=13, fontweight='bold', pad=12)
ax.set_ylabel('Average number of views', fontsize=10)
ax.set_ylim(0, 600000)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Add labels with the exact valuesabove each barfor bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, height + 15000,
            f'{height:,.0f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('vistas_claim_vs_opinion.png', dpi=300)
plt.show()